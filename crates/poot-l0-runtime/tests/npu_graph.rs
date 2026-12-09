//! Intel-NPU rows for `ZE_extension_graph`: an OpenVINO graph the VPU emitter wrote, compiled by the driver's
//! graph compiler and run on the NPU through `poot-l0-runtime`, against the values the graph computes.
//!
//! `#[ignore]`d: they need the Intel NPU, the Level Zero loader, the NPU driver and its compiler on the library
//! path, none of which the model-free lane has. Run them on the Lunar Lake laptop with `just test-device-l0`.

#![expect(
    unsafe_code,
    reason = "loading a native graph blob is an unsafe Level Zero call"
)]

use std::time::Duration;

use poot_l0_runtime::{
    CompilerDevice, GraphDirection, GraphIr, GraphPrecision, L0Context, L0Error,
};
use poot_tensor::float::f32_to_f16;

const N: usize = 16;

/// An OpenVINO IR model and the constant blob it points into.
struct Ir {
    xml: String,
    weights: Vec<u8>,
}

/// The IR of `a + b` over two F16 `[1, 16]` inputs, written out the way the NPU crate's emitter spells it (the
/// emitter's own rows pin that text; this runtime's rows only need a graph the driver's compiler accepts).
fn add_ir() -> Ir {
    let port = |id: u32, names: &str| {
        format!(r#"<port id="{id}" precision="FP16"{names}><dim>1</dim><dim>{N}</dim></port>"#)
    };
    let parameter = |id: u32, name: &str| {
        format!(
            r#"<layer id="{id}" name="{name}" type="Parameter" version="opset1"><data shape="1,{N}" element_type="f16"/><output>{}</output></layer>"#,
            port(0, &format!(r#" names="{name}""#))
        )
    };
    let xml = format!(
        concat!(
            r#"<?xml version="1.0"?><net name="add" version="11"><layers>"#,
            "{a}{b}",
            r#"<layer id="2" name="v2" type="Add" version="opset1"><data auto_broadcast="numpy"/><input>{p0}{p1}</input><output>{out}</output></layer>"#,
            r#"<layer id="3" name="result_0" type="Result" version="opset1"><input>{res}</input></layer>"#,
            r#"</layers><edges>"#,
            r#"<edge from-layer="0" from-port="0" to-layer="2" to-port="0"/><edge from-layer="1" from-port="0" to-layer="2" to-port="1"/>"#,
            r#"<edge from-layer="2" from-port="2" to-layer="3" to-port="0"/>"#,
            r#"</edges></net>"#
        ),
        a = parameter(0, "a"),
        b = parameter(1, "b"),
        p0 = port(0, ""),
        p1 = port(1, ""),
        out = port(2, r#" names="v2""#),
        res = port(0, ""),
    );
    Ir {
        xml,
        weights: Vec::new(),
    }
}

fn words(values: impl Iterator<Item = f32>) -> Vec<u8> {
    values.flat_map(|v| f32_to_f16(v).to_le_bytes()).collect()
}

fn npu() -> L0Context {
    L0Context::open().expect("an NPU context")
}

/// An IR graph compiles, reports the arguments the compiler built, runs, and its native blob loads without the
/// compiler to the same answer.
#[test]
#[ignore = "needs the Intel NPU with its Level Zero driver and graph compiler (the Lunar Lake laptop)"]
fn an_ir_graph_compiles_runs_and_its_blob_reloads_to_the_same_answer() {
    let context = npu();
    assert_eq!(context.vendor_id(), 0x8086);
    let properties = context.graph_device_properties().unwrap();
    assert!(properties.compiler_version.0 > 0, "{properties:?}");

    let ir = add_ir();
    let ir = GraphIr {
        xml: ir.xml.as_bytes(),
        weights: &ir.weights,
    };
    let compiled = context.compile_graph(&ir, "").expect("the add compiles");
    let arguments: Vec<_> = compiled
        .arguments()
        .iter()
        .map(|a| {
            (
                a.name.as_str(),
                a.direction,
                a.precision,
                a.dims[..2].to_vec(),
            )
        })
        .collect();
    assert_eq!(
        arguments,
        [
            (
                "a",
                GraphDirection::Input,
                GraphPrecision::Fp16,
                vec![1, 16]
            ),
            (
                "b",
                GraphDirection::Input,
                GraphPrecision::Fp16,
                vec![1, 16]
            ),
            (
                "v2",
                GraphDirection::Output,
                GraphPrecision::Fp16,
                vec![1, 16]
            ),
        ]
    );

    let run = |graph: &poot_l0_runtime::L0Graph| {
        let mut buffers: Vec<_> = (0..3).map(|_| context.alloc_host(2 * N).unwrap()).collect();
        let a = words((0..N).map(|i| i as f32));
        let b = words((0..N).map(|i| 0.5 * i as f32));
        buffers[0]
            .write(0..2 * N, |bytes| bytes.copy_from_slice(&a))
            .unwrap();
        buffers[1]
            .write(0..2 * N, |bytes| bytes.copy_from_slice(&b))
            .unwrap();
        let mut recording = context.begin_recording().unwrap();
        recording
            .execute_graph(graph, &[&buffers[0], &buffers[1], &buffers[2]])
            .unwrap();
        let recording = recording.finish().unwrap();
        context
            .execute(&recording, Duration::from_secs(10))
            .unwrap();
        let mut out = vec![0u8; 2 * N];
        buffers[2].read(0, &mut out).unwrap();
        out
    };
    let want = words((0..N).map(|i| 1.5 * i as f32));
    assert_eq!(run(&compiled), want);

    let blob = compiled.native_binary().unwrap();
    assert!(blob.len() > 1000, "a whole blob: {} bytes", blob.len());
    // SAFETY: `blob` is the unmodified `native_binary` of a graph this context's compiler just built.
    let loaded = unsafe { context.load_native_graph(&blob) }.expect("the blob loads");
    assert_eq!(loaded.arguments(), compiled.arguments());
    assert_eq!(
        run(&loaded),
        want,
        "the reloaded blob computes the same answer"
    );
}

/// A recording binds its buffers when an execution is appended and replays over whatever those buffers hold
/// now; the runtime refuses what belongs to another context, a wrong argument count and a mismatched copy before
/// the driver sees them.
#[test]
#[ignore = "needs the Intel NPU with its Level Zero driver and graph compiler (the Lunar Lake laptop)"]
fn a_recording_replays_over_new_inputs_and_refuses_what_is_not_its_own() {
    let context = npu();
    let ir = add_ir();
    let graph = context
        .compile_graph(
            &GraphIr {
                xml: ir.xml.as_bytes(),
                weights: &ir.weights,
            },
            "",
        )
        .unwrap();
    let mut a = context.alloc_host(2 * N).unwrap();
    let mut b = context.alloc_host(2 * N).unwrap();
    let out = context.alloc_host(2 * N).unwrap();

    let mut builder = context.begin_recording().unwrap();
    assert!(matches!(
        builder.execute_graph(&graph, &[&a, &b]),
        Err(L0Error::ArgumentCount {
            expected: 3,
            given: 2
        })
    ));
    let other = npu();
    let foreign = other.alloc_host(2 * N).unwrap();
    assert!(matches!(
        builder.execute_graph(&graph, &[&a, &foreign, &out]),
        Err(L0Error::ForeignResource { resource: "buffer" })
    ));
    let short = context.alloc_host(2 * N - 2).unwrap();
    assert!(matches!(
        builder.copy(&short, &a),
        Err(L0Error::TransferLength { .. })
    ));
    builder.execute_graph(&graph, &[&a, &b, &out]).unwrap();
    let recording = builder.finish().unwrap();
    assert!(matches!(
        other.execute(&recording, Duration::from_secs(1)),
        Err(L0Error::ForeignResource {
            resource: "recording",
        })
    ));

    for round in 0..3 {
        let base = 10.0 * round as f32;
        a.write(0..2 * N, |bytes| {
            bytes.copy_from_slice(&words((0..N).map(|i| base + i as f32)))
        })
        .unwrap();
        b.write(0..2 * N, |bytes| {
            bytes.copy_from_slice(&words((0..N).map(|_| 1.0)))
        })
        .unwrap();
        context
            .execute(&recording, Duration::from_secs(10))
            .unwrap();
        let mut got = vec![0u8; 2 * N];
        out.read(0, &mut got).unwrap();
        assert_eq!(
            got,
            words((0..N).map(|i| base + i as f32 + 1.0)),
            "replay {round}"
        );
    }
}

/// The driver's memory query is about the DDR this context's allocations come from: a host allocation shows
/// in the context's allocated bytes by at least its size, and leaves it when it drops. The total is the system's
/// RAM, which the host reads as `MemTotal` (the pinned driver's figure, `npu-stack.pin`).
///
/// Mutation: query `ZE_GRAPH_QUERY_MEMORY_DRIVER_CACHE` (`0x2`) in place of the DDR one; the allocation does
/// not show.
#[test]
#[ignore = "needs the Intel NPU with its Level Zero driver and graph compiler (the Lunar Lake laptop)"]
fn the_memory_query_counts_this_contexts_allocations_against_the_systems_ram() {
    const BYTES: usize = 64 << 20;
    let context = npu();
    let memory = || {
        context
            .memory()
            .expect("the query runs")
            .expect("the driver states the figures")
    };
    let before = memory().allocated_bytes;
    let buffer = context.alloc_host(BYTES).unwrap();
    let during = memory().allocated_bytes;
    drop(buffer);
    let after = memory().allocated_bytes;
    let total = memory().total_bytes;
    eprintln!("NPU memory: {total} total; allocated {before}, with {BYTES} more {during}");
    assert!(
        during >= before + BYTES as u64,
        "{before} then {during} of {total}"
    );
    assert_eq!(after, before, "{during} of {total}");

    let meminfo = std::fs::read_to_string("/proc/meminfo").expect("a Linux host");
    let ram = poot_runtime_common::host_memory::meminfo_bytes(&meminfo, "MemTotal")
        .expect("Linux reports MemTotal");
    assert_eq!(total, ram);
}

/// What the driver states of the device its compiler builds for, which a blob cache's key holds, is what the
/// kernel states of the NPU: the PCI device id and revision in sysfs, and the part's compute tiles (the Lunar
/// Lake NPU4 of the Core Ultra 7 258V this lane runs on has six; sysfs states no count).
///
/// Mutations, each red: read the revision from `flags`, or the tiles from `num_threads_per_eu`, in
/// `L0Context::open`.
#[test]
#[ignore = "needs the Intel NPU with its Level Zero driver and graph compiler (the Lunar Lake laptop)"]
fn the_compiler_device_is_the_npu_the_kernel_states() {
    const NPU4_TILES: u32 = 6;
    let context = npu();
    let npu = std::fs::read_dir("/sys/class/accel")
        .expect("the kernel lists its accelerators")
        .map(|entry| entry.expect("an accelerator").path().join("device"))
        .find(|device| read_hex(device, "vendor") == context.vendor_id())
        .expect("an Intel accelerator");
    assert_eq!(
        context.compiler_device(),
        CompilerDevice {
            device_id: read_hex(&npu, "device"),
            revision: read_hex(&npu, "revision"),
            tiles: NPU4_TILES,
        }
    );
}

/// A `0x..` value of a sysfs file.
fn read_hex(device: &std::path::Path, file: &str) -> u32 {
    let text = std::fs::read_to_string(device.join(file)).expect("a sysfs file");
    let digits = text.trim().strip_prefix("0x").expect("a hex value");
    u32::from_str_radix(digits, 16).expect("a hex value")
}

/// The compiler lists the layers it takes, and a graph it cannot parse fails with its own log naming the layer.
#[test]
#[ignore = "needs the Intel NPU with its Level Zero driver and graph compiler (the Lunar Lake laptop)"]
fn the_compiler_lists_its_layers_and_names_what_it_cannot_parse() {
    let context = npu();
    let ir = add_ir();
    let supported = context
        .query_supported_layers(
            &GraphIr {
                xml: ir.xml.as_bytes(),
                weights: &ir.weights,
            },
            "",
        )
        .unwrap();
    assert!(supported.iter().any(|name| name == "v2"), "{supported:?}");

    let bad = ir.xml.replace("type=\"Add\"", "type=\"Bucketize\"");
    let Err(L0Error::GraphBuild { log, .. }) = context.compile_graph(
        &GraphIr {
            xml: bad.as_bytes(),
            weights: &ir.weights,
        },
        "",
    ) else {
        panic!("a layer type outside the opset must fail to build");
    };
    assert!(log.contains("Bucketize"), "{log}");
}

/// The open descriptors of this process.
fn descriptors() -> usize {
    std::fs::read_dir("/proc/self/fd")
        .expect("/proc/self/fd")
        .count()
}

/// POOT-1279: an exported allocation gives the caller a descriptor of its own, of a dma-buf of the whole
/// allocation, which outlives the buffer, and the driver keeps none: it neither closes the caller's at the free,
/// nor a descriptor the process opened since, nor leaves one open once the caller's drops.
///
/// Mutation: leak the driver's descriptor (`std::mem::forget(exported)` after the duplicate in
/// `L0HostBuffer::export_dma_buf`): the count does not come back.
#[test]
#[ignore = "needs the Intel NPU with its Level Zero driver (the Lunar Lake laptop)"]
fn an_exported_allocation_gives_the_caller_a_descriptor_that_outlives_it() {
    use std::io::{Seek, SeekFrom};

    const LEN: usize = 1 << 20;
    let context = npu();
    let before = descriptors();
    let buffer = context.alloc_host(LEN).unwrap();
    let exported = buffer.export_dma_buf().unwrap();
    // Opened after the export, it takes the lowest free descriptor.
    let opened = std::fs::File::open("/dev/null").unwrap();
    drop(buffer);
    opened
        .metadata()
        .expect("the driver closes nothing at the free");
    let mut dma_buf = std::fs::File::from(exported);
    assert_eq!(dma_buf.seek(SeekFrom::End(0)).unwrap(), LEN as u64);
    drop((dma_buf, opened));
    assert_eq!(descriptors(), before, "the driver keeps no descriptor");
}
