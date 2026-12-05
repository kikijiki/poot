//! Checkpoint rows of the text services: the real chat templates and GGUF vocabularies of the models under
//! `POOT_MODELS_DIR`. Each row returns early when its checkpoint is absent. They sit here, not in
//! `poot-text`, because a GGUF header is read by `poot-load` and `poot-text` has no edge to it.

mod chat_template_checkpoints {
    use poot_load::gguf::GgufIndex;
    use poot_text::{ChatFormat, ChatTemplate, TextCodec, chat_from_files};
    use tokenizers::Tokenizer;
    use tokenizers::models::wordlevel::WordLevel;

    /// The chat template and bos/eos strings of the checkpoint directory `dir`.
    fn chat_from_dir(dir: &std::path::Path) -> (Option<String>, Option<String>, Option<String>) {
        let config = std::fs::read(dir.join("tokenizer_config.json")).ok();
        let jinja = std::fs::read_to_string(dir.join("chat_template.jinja")).ok();
        chat_from_files(config.as_deref(), jinja.as_deref()).expect("chat files parse")
    }

    const MSGS: &[(&str, &str)] = &[("system", "Be terse."), ("user", "Hi")];

    /// `messages` (a raw OpenAI `messages` array) rendered through the jinja `template`, as the chat endpoint
    /// renders them. No token is looked up, so the codec's tokenizer is an empty word list.
    fn render(
        template: &str,
        messages: &serde_json::Value,
        bos: Option<&str>,
        eos: Option<&str>,
        tools: Option<&serde_json::Value>,
    ) -> poot_text::Result<String> {
        let model = WordLevel::builder()
            .vocab([("<unk>".to_string(), 0u32)].into_iter().collect())
            .unk_token("<unk>".to_string())
            .build()
            .expect("build wordlevel model");
        let codec = TextCodec::with_tokenizer(
            Tokenizer::new(model),
            None,
            0,
            ChatFormat::ChatML,
            ChatTemplate {
                template: Some(template.to_string()),
                bos_token: bos.map(str::to_string),
                eos_token: eos.map(str::to_string),
            },
        );
        Ok(codec.render_chat_value(messages, tools)?.prompt)
    }

    /// A conversation of `(role, content)` pairs rendered through a jinja chat template, as the
    /// `messages` array of an OpenAI request.
    fn render_chat(
        template: &str,
        messages: &[(&str, &str)],
        bos: Option<&str>,
        eos: Option<&str>,
        tools: Option<&serde_json::Value>,
    ) -> poot_text::Result<String> {
        let messages: Vec<_> = messages
            .iter()
            .map(|(role, content)| serde_json::json!({ "role": role, "content": content }))
            .collect();
        render(
            template,
            &serde_json::Value::Array(messages),
            bos,
            eos,
            tools,
        )
    }

    #[test]
    fn real_qwen_template_renders_with_role_markers() {
        // The qwen2.5-0.5b chat_template (read from tokenizer_config.json) renders through the jinja path and
        // contains the expected markers. Skipped when the model is absent. (The bare qwen2.5-0.5b download omits
        // tokenizer_config.json; the awq variant ships the same template.)
        let Some(dir) = poot_test_util::model_path(poot_test_util::checkpoint!("qwen2.5-0.5b-awq"))
        else {
            return;
        };
        let (tmpl, bos, eos) = chat_from_dir(&dir);
        let tmpl = tmpl.expect("qwen2.5-0.5b ships a chat_template");
        let out = render_chat(&tmpl, MSGS, bos.as_deref(), eos.as_deref(), None).unwrap();
        assert!(out.contains("<|im_start|>user\nHi<|im_end|>"), "got: {out}");
        assert!(out.ends_with("<|im_start|>assistant\n"), "got: {out}");
        // The shipped qwen template (no-tools path) is a true drop-in for the hardcoded ChatML render.
        assert_eq!(out, ChatFormat::ChatML.render(MSGS), "got: {out}");
    }

    #[test]
    fn tools_render_into_the_qwen_prompt_and_none_is_unchanged() {
        // Passing a `tools` array fires the qwen template's tool-use branch (the function schema + the <tool_call>
        // instruction land in the prompt); passing None is byte-identical to the no-tools render. Skipped when the
        // qwen2.5 template is absent.
        let Some(dir) = poot_test_util::model_path(poot_test_util::checkpoint!("qwen2.5-0.5b-awq"))
        else {
            return;
        };
        let (tmpl, bos, eos) = chat_from_dir(&dir);
        let tmpl = tmpl.expect("qwen2.5 ships a chat_template");
        let tools = serde_json::json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"]
                }
            }
        }]);
        let with = render_chat(&tmpl, MSGS, bos.as_deref(), eos.as_deref(), Some(&tools)).unwrap();
        assert!(with.contains("get_weather"), "tool name missing: {with}");
        assert!(
            with.contains("<tool_call>"),
            "tool-call instruction missing: {with}"
        );
        // None is the unchanged no-tools render.
        let without = render_chat(&tmpl, MSGS, bos.as_deref(), eos.as_deref(), None).unwrap();
        assert!(!without.contains("get_weather"));
        assert!(!without.contains("<tools>"));
    }

    #[test]
    fn multi_turn_tool_conversation_renders() {
        // Multi-turn: a conversation carrying an assistant `tool_calls` turn (content null) and a `role: "tool"`
        // result must render through the qwen template: the assistant's call is re-emitted and the tool result reaches
        // the prompt. Skipped when no qwen2.5 template (with a tool branch) is local.
        let Some(dir) = poot_test_util::model_path(poot_test_util::checkpoint!("qwen2.5-0.5b-awq"))
        else {
            return;
        };
        let (tmpl, bos, eos) = chat_from_dir(&dir);
        let tmpl = tmpl.expect("qwen2.5 ships a chat_template");
        let tools = serde_json::json!([{
            "type": "function",
            "function": { "name": "get_weather", "parameters": {
                "type": "object", "properties": { "city": { "type": "string" } } } }
        }]);
        let messages = serde_json::json!([
            { "role": "user", "content": "What is the weather in Paris?" },
            { "role": "assistant", "content": serde_json::Value::Null, "tool_calls": [
                { "id": "call_0", "type": "function",
                  "function": { "name": "get_weather", "arguments": "{\"city\": \"Paris\"}" } }
            ]},
            { "role": "tool", "tool_call_id": "call_0", "name": "get_weather",
              "content": "{\"temp_c\": 18, \"sky\": \"sunny\"}" },
        ]);
        let out = render(
            &tmpl,
            &messages,
            bos.as_deref(),
            eos.as_deref(),
            Some(&tools),
        )
        .unwrap();
        // the assistant turn's tool call is re-rendered, and the tool result lands in the prompt.
        assert!(
            out.contains("get_weather"),
            "assistant tool call missing: {out}"
        );
        assert!(out.contains("sunny"), "tool result missing: {out}");
        assert!(
            out.contains("tool_response") || out.contains("<tool_call>"),
            "no tool markup: {out}"
        );
        // the prompt ends ready for the assistant's next turn.
        assert!(
            out.trim_end().ends_with("assistant"),
            "no generation prompt: {out}"
        );
    }

    #[test]
    fn real_gemma4_chat_template_renders_via_jinja_not_the_chatformat_fallback() {
        // The production repro: serving gemma4 logged `gemma4 chat_template render failed (...
        // unknown method: map has no method named get ...); falling back to ChatFormat`. This reads the real GGUF's
        // `tokenizer.chat_template` (header-only via GgufIndex::parse over a mapping, no tensor data) and renders a 2-message
        // conversation through it, asserting it succeeds and uses role-specific gemma markup (proving the real
        // template rendered, not a fallback). Skipped when the model is absent from POOT_MODELS_DIR.
        let Some(path) = poot_test_util::model_path(poot_test_util::checkpoint!(
            "gemma-4-31B-it-GGUF/gemma-4-31B-it-UD-Q4_K_XL.gguf"
        )) else {
            return;
        };
        assert!(path.is_file(), "not a file: {}", path.display());
        let g = GgufIndex::parse(
            &poot_quant::StoredBytes::map(std::fs::File::open(path).unwrap()).unwrap(),
        )
        .expect("load gemma4 gguf header/metadata");
        let tmpl = g
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .expect("gemma4 GGUF ships tokenizer.chat_template")
            .to_string();
        let messages = serde_json::json!([
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "content": "Paris."},
        ]);
        let out = render(&tmpl, &messages, None, None, None)
            .expect("the real gemma4 chat_template must render (this is the reported bug)");
        eprintln!("gemma4 chat_template render:\n{out}");
        // The gemma4 turn markup, in conversation order: a user turn carrying the question, then a model turn
        // (the `assistant` role is named `model`) carrying the answer. The ChatFormat fallback writes none of it.
        let position = |needle: &str| {
            out.find(needle)
                .unwrap_or_else(|| panic!("the rendered prompt has no `{needle}`: {out}"))
        };
        let user_turn = position("<|turn>user\n");
        let question = position("What is the capital of France?");
        let model_turn = position("<|turn>model\n");
        let answer = position("Paris.");
        assert!(
            user_turn < question && question < model_turn && model_turn < answer,
            "the turns are out of order: {out}"
        );
    }

    #[test]
    fn real_qwen4_35b_a3b_chat_template_and_qwen4_pre_tokenizer_load_from_gguf() {
        let Some(path) = poot_test_util::model_path(poot_test_util::checkpoint!(
            "Qwen4-35B-A3B-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
        )) else {
            return;
        };
        let shards: Vec<poot_quant::StoredBytes> = poot_load::gguf::shard_paths(&path)
            .iter()
            .map(|p| poot_quant::StoredBytes::map(std::fs::File::open(p).unwrap()).unwrap())
            .collect();
        let g = GgufIndex::parse_shards(&shards).expect("load Qwen4-35B-A3B GGUF headers");
        assert_eq!(
            g.get("tokenizer.ggml.pre").and_then(|v| v.as_str()),
            Some("qwen4")
        );
        let vocab = crate::driver::gguf_vocab::gguf_vocab(&g).expect("gguf vocab");
        let codec =
            TextCodec::from_gguf(&vocab, vocab.eos_token_id.unwrap_or(0), ChatFormat::ChatML)
                .expect("build Qwen4 GGUF tokenizer");
        assert_eq!(
            codec.encode("2026").unwrap().len(),
            4,
            "qwen4 pre-tokenizer splits ASCII digits individually"
        );
        let messages = serde_json::json!([
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "content": "Paris."},
        ]);
        let out = codec
            .render_chat_value(&messages, None)
            .expect("Qwen4-35B-A3B chat_template with {% generation %} renders via Jinja")
            .prompt;
        assert!(
            out.contains("Reasoning effort is set to high.<|im_end|>")
                && out.contains("<|im_start|>user\nWhat is the capital of France?<|im_end|>")
                && out.contains("<|im_start|>assistant\n<think></think>Paris.<|im_end|>"),
            "unexpected Qwen4 rendered prompt: {out}"
        );
    }
}

mod phi3_gguf_inspect_legacy {
    use crate::driver::gguf_vocab::gguf_vocab;
    use poot_load::gguf::GgufIndex;
    use poot_text::{ChatFormat, TextCodec};

    // The Phi3 chat template emits `<|user|>`/`<|end|>`/`<|assistant|>`. For the server's chat path,
    // poot's GGUF tokenizer must encode each as a single special-token id, not literal-text pieces. This
    // loads only the phi3 GGUF tokenizer (no weights) and checks that (spec 034's Phi3 arm; full coherence
    // is covered by the phi3 GGUF generate test and the ChatFormat render unit tests).
    #[test]
    #[ignore = "needs the phi-3-mini GGUF under POOT_MODELS_DIR"]
    fn phi3_gguf_chat_special_tokens_are_single_ids() {
        let Some(path) = poot_test_util::model_path(poot_test_util::checkpoint!(
            "phi-3-mini-gguf/Phi-3-mini-4k-instruct-q4.gguf"
        )) else {
            return;
        };
        let g = GgufIndex::parse(
            &poot_quant::StoredBytes::map(std::fs::File::open(&path).unwrap()).unwrap(),
        )
        .expect("load phi3 gguf");
        let vocab = gguf_vocab(&g).expect("gguf vocab");
        let codec = TextCodec::from_gguf(&vocab, vocab.eos_token_id.unwrap_or(0), ChatFormat::Phi3)
            .expect("build phi3 gguf tokenizer");
        let tok = codec.tokenizer();
        for marker in ["<|user|>", "<|assistant|>", "<|end|>", "<|system|>"] {
            let ids = tok
                .encode(marker, false)
                .expect("encode")
                .get_ids()
                .to_vec();
            eprintln!("{marker} -> {ids:?}");
            assert_eq!(
                ids.len(),
                1,
                "phi3 chat marker {marker} must be ONE special-token id, got {ids:?} (it would be \
                 split into literal text otherwise, corrupting the chat prompt)"
            );
        }
        // Sanity: the full Phi3-rendered conversation round-trips back to text containing the markers.
        let prompt = ChatFormat::Phi3.render(&[("user", "Hi")]);
        let ids = tok
            .encode(prompt.as_str(), false)
            .expect("encode prompt")
            .get_ids()
            .to_vec();
        let back = tok.decode(&ids, false).expect("decode");
        assert!(
            back.contains("<|user|>") && back.contains("<|assistant|>"),
            "roundtrip: {back:?}"
        );
    }

    // The Phi-3-mini-4k GGUF as the loader reads it: the architecture, the dimensions the phi3 builder derives its
    // shapes from, full-width rotary embeddings with no LongRoPE factor tensors (that is the 128k variant), and the
    // fused attention (`attn_qkv`) and gate/up (`ffn_up`) weights the loader splits. Header-only (no tensor data).
    // Run with: cargo test -p poot-llm phi3_gguf_metadata -- --ignored
    #[test]
    #[ignore = "needs the phi-3-mini GGUF under POOT_MODELS_DIR"]
    fn phi3_gguf_metadata() {
        let Some(path) = poot_test_util::model_path(poot_test_util::checkpoint!(
            "phi-3-mini-gguf/Phi-3-mini-4k-instruct-q4.gguf"
        )) else {
            return;
        };
        let g = GgufIndex::parse(
            &poot_quant::StoredBytes::map(std::fs::File::open(&path).unwrap()).unwrap(),
        )
        .expect("load phi3 gguf");
        assert_eq!(g.architecture(), Some("phi3"));
        let number = |key: &str| -> u64 {
            g.get(key)
                .and_then(|v| v.as_u64())
                .unwrap_or_else(|| panic!("the phi3 GGUF carries no numeric `{key}`"))
        };
        let (heads, kv_heads) = (
            number("phi3.attention.head_count"),
            number("phi3.attention.head_count_kv"),
        );
        let (hidden, ffn) = (
            number("phi3.embedding_length"),
            number("phi3.feed_forward_length"),
        );
        assert_eq!(
            (number("phi3.block_count"), number("phi3.context_length")),
            (32, 4096)
        );
        assert_eq!((heads, kv_heads, hidden, ffn), (32, 32, 3072, 8192));
        assert_eq!(
            number("phi3.rope.dimension_count"),
            hidden / heads,
            "Phi-3-mini rotates the whole head"
        );
        let dims = |name: &str| -> Vec<u64> {
            g.tensors
                .get(name)
                .unwrap_or_else(|| panic!("the phi3 GGUF has no tensor `{name}`"))
                .dims
                .clone()
        };
        let head_dim = hidden / heads;
        assert_eq!(
            dims("blk.0.attn_qkv.weight"),
            [hidden, (heads + 2 * kv_heads) * head_dim],
            "attention is one fused q/k/v weight"
        );
        assert_eq!(
            dims("blk.0.ffn_up.weight"),
            [hidden, 2 * ffn],
            "gate and up are one fused weight"
        );
        assert!(
            !g.tensors.keys().any(|name| name.contains("rope_factors")),
            "the 4k model carries no LongRoPE factor tensors"
        );
    }
}

mod gemma_tokenizer {
    use crate::driver::gguf_vocab::gguf_vocab;
    use poot_load::gguf::GgufIndex;
    use poot_text::{ChatFormat, TextCodec};
    use tokenizers::Tokenizer;

    #[test]
    #[ignore = "needs the phi-4-mini tokenizer.json under POOT_MODELS_DIR"]
    fn phi3_tokenizer_roundtrips() {
        // phi-4-mini uses the o200k (vocab 200064) BPE tokenizer; confirm the tokenizers-crate path encodes a
        // plain prompt to a sane, non-empty id list that decodes back (a mis-encode would feed the model
        // garbage).
        let Some(tjson) =
            poot_test_util::model_path(poot_test_util::checkpoint!("phi-4-mini/tokenizer.json"))
        else {
            return;
        };
        let tok = Tokenizer::from_file(tjson).expect("load phi tokenizer.json");
        let prompt = "The capital of France is";
        let enc = tok.encode(prompt, false).expect("encode");
        let ids = enc.get_ids();
        eprintln!("phi3 encode {prompt:?} -> {ids:?}");
        assert!(!ids.is_empty(), "empty encoding");
        assert!(
            ids.iter().all(|&i| i < 200064),
            "id out of vocab range: {ids:?}"
        );
        let back = tok.decode(ids, false).expect("decode");
        eprintln!("phi3 decode -> {back:?}");
        assert_eq!(back.trim(), prompt, "roundtrip mismatch");
    }

    #[test]
    #[ignore = "needs the gemma-3-1b GGUF + safetensors tokenizer.json under POOT_MODELS_DIR"]
    fn gguf_spm_matches_hf_tokenizer() {
        let Some(gguf) = poot_test_util::model_path(poot_test_util::checkpoint!(
            "gemma-3-1b-gguf/gemma-3-1b-it-Q4_K_M.gguf"
        )) else {
            return;
        };
        let Some(tjson) =
            poot_test_util::model_path(poot_test_util::checkpoint!("gemma-3-1b-it/tokenizer.json"))
        else {
            return;
        };
        let g = GgufIndex::parse(
            &poot_quant::StoredBytes::map(std::fs::File::open(gguf).unwrap()).unwrap(),
        )
        .unwrap();
        let vocab = gguf_vocab(&g).expect("gguf vocab");
        let codec =
            TextCodec::from_gguf(&vocab, vocab.eos_token_id.unwrap_or(0), ChatFormat::ChatML)
                .expect("build gguf spm-bpe tokenizer");
        let bos = vocab.bos_token_id.expect("the gemma GGUF names its BOS");
        // `TextCodec::encode` is the one encoder (the SentencePiece port) and frames the text with BOS; the HF
        // tokenizer is the reference and adds nothing.
        let ours = |text: &str| {
            let ids = codec.encode(text).unwrap();
            assert_eq!(ids.first(), Some(&bos), "BOS leads {text:?}");
            ids[1..].to_vec()
        };
        let hf = Tokenizer::from_file(tjson).expect("load tokenizer.json");
        // Validated: whole-word text (space-separated, no attached punctuation) tokenizes bit-exactly vs HF
        // via the ignore_merges + U+2581-split path, including the SentencePiece dummy-space prefix (a leading
        // word -> "▁The" when add_space_prefix defaults true; gemma sets it false); bit-exact vs `llama-tokenize`
        // for gemma3 plain+chat and olmo2 (2026-07-28). Open: chunks that fall to the reconstructed BPE merges
        // (a non-vocab word such as "Testing"/"fox" in a small-vocab model like phi3, or attached punctuation
        // "Hello,") still differ from HF's SP-BPE merge order. This asserts the validated cases and reports
        // subword.
        let exact = ["The capital of France is", "def add a b return a plus b"];
        let wip = ["Hello, world!", "Multi-token   spaces and mixed text."];
        for s in exact {
            let a = ours(s);
            let b = hf.encode(s, false).unwrap().get_ids().to_vec();
            assert_eq!(a, b, "whole-word sample should match HF exactly: {s:?}");
            eprintln!("exact {s:?} -> {} ids", a.len());
        }
        for s in wip {
            let a = ours(s);
            let b = hf.encode(s, false).unwrap().get_ids().to_vec();
            eprintln!("wip   {s:?} match={}\n  gguf={a:?}\n  hf  ={b:?}", a == b);
        }
    }
}

/// `TextCodec::encode` against llama.cpp's own token ids on the Llama-3.2-1B vocabulary (the llama-bpe
/// pre-tokenizer: digits in runs of up to three from the left, the llama3 regex splits, BOS from the
/// file's defaults). Skips when the checkpoint is absent from the models directory.
mod llama3_golden_tests {
    use crate::driver::gguf_vocab::gguf_vocab;
    use poot_load::gguf::GgufIndex;
    use poot_text::{ChatFormat, TextCodec};

    /// `(text, ids)`, each recorded with
    /// `llama-tokenize -m Llama-3.2-1B-Instruct-Q4_K_M.gguf -f <file holding exactly the text> --ids`
    /// (llama.cpp build of the dev box, 2026-10-06). BOS 128000 leads every row: llama.cpp adds it for
    /// the llama-bpe pre-tokenizer.
    const GOLDEN: &[(&str, &[u32])] = &[
        ("", &[128000]),
        ("x", &[128000, 87]),
        (
            "The number 4719 and 1234567 and 0042",
            &[
                128000, 791, 1396, 220, 20617, 24, 323, 220, 4513, 10961, 22, 323, 220, 8759, 17,
            ],
        ),
        (
            "Total: 3.14159, 2024-10-06, 1000000",
            &[
                128000, 7749, 25, 220, 18, 13, 9335, 2946, 11, 220, 2366, 19, 12, 605, 12, 2705,
                11, 220, 1041, 931, 15,
            ],
        ),
        (
            "héllo wörld, 你好世界, 😀 café",
            &[
                128000, 71, 19010, 385, 289, 9603, 509, 11, 118195, 53901, 102616, 11, 91416, 53050,
            ],
        ),
        ("a  b   c    d", &[128000, 64, 220, 293, 256, 272, 262, 294]),
        (
            "line one\n\n\nline two\r\n  indented",
            &[128000, 1074, 832, 1432, 1074, 1403, 319, 220, 1280, 16243],
        ),
        (
            "fn main() {\n    println!(\"{}\", x[0] + 12);\n}",
            &[
                128000, 8998, 1925, 368, 341, 262, 14069, 80978, 865, 58, 15, 60, 489, 220, 717,
                317, 92,
            ],
        ),
        (
            "don't I'll WE'RE can't",
            &[128000, 15357, 956, 358, 3358, 20255, 95253, 649, 956],
        ),
        (
            "hi<|eot_id|>x<|start_header_id|>user<|end_header_id|>",
            &[128000, 6151, 128009, 87, 128006, 882, 128007],
        ),
        (
            "  leading and trailing   ",
            &[128000, 220, 6522, 323, 28848, 262],
        ),
    ];

    /// The qwen2 pre-tokenizer on the Qwen2.5-0.5B vocabulary (one digit per token, no BOS), recorded as
    /// above with `qwen2.5-0.5b-instruct-q4_k_m.gguf`. The upper-case contractions and the newline runs
    /// are where the qwen2 regex differs from the GPT-2 split, so a wrong selector changes these ids.
    #[test]
    fn qwen2_encode_equals_llama_cpp_token_ids() {
        const GOLDEN: &[(&str, &[u32])] = &[
            (
                "The number 4719 and 1234567, don't  go\nx",
                &[
                    785, 1372, 220, 19, 22, 16, 24, 323, 220, 16, 17, 18, 19, 20, 21, 22, 11, 1513,
                    944, 220, 728, 198, 87,
                ],
            ),
            ("WE'RE I'LL", &[12457, 94153, 358, 6, 4086]),
            ("a \n\nb  \n  c", &[64, 4710, 65, 2303, 220, 272]),
        ];
        let Some(path) = poot_test_util::model_path(poot_test_util::checkpoint!(
            "qwen2.5-0.5b-gguf/qwen2.5-0.5b-instruct-q4_k_m.gguf"
        )) else {
            return;
        };
        let g = GgufIndex::parse(
            &poot_quant::StoredBytes::map(std::fs::File::open(&path).unwrap()).unwrap(),
        )
        .expect("open the Qwen2.5 GGUF");
        let codec = TextCodec::from_gguf(
            &gguf_vocab(&g).expect("gguf vocab"),
            151645,
            ChatFormat::ChatML,
        )
        .expect("build codec");
        for (text, want) in GOLDEN {
            assert_eq!(
                &codec.encode(text).expect("encode"),
                want,
                "token ids of {text:?} differ from llama.cpp"
            );
        }
    }

    #[test]
    fn encode_equals_llama_cpp_token_ids() {
        let Some(path) = poot_test_util::model_path(poot_test_util::checkpoint!(
            "llama-3.2-1b-gguf/Llama-3.2-1B-Instruct-Q4_K_M.gguf"
        )) else {
            return;
        };
        let g = GgufIndex::parse(
            &poot_quant::StoredBytes::map(std::fs::File::open(&path).unwrap()).unwrap(),
        )
        .expect("open the Llama-3.2-1B GGUF");
        let codec = TextCodec::from_gguf(
            &gguf_vocab(&g).expect("gguf vocab"),
            128009,
            ChatFormat::ChatML,
        )
        .expect("build codec");
        for (text, want) in GOLDEN {
            assert_eq!(
                &codec.encode(text).expect("encode"),
                want,
                "token ids of {text:?} differ from llama.cpp"
            );
        }
    }
}
