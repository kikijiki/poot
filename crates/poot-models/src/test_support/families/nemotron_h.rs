//! The synthetic checkpoint fixtures of `architectures/nemotron_h.rs`.

use crate::registry::Fixture;

const BASE_JSON: &str = r#"{"model_type":"nemotron_h","vocab_size":48,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":4,"hybrid_override_pattern":"M*M-","mamba_num_heads":4,"mamba_head_dim":8,"ssm_state_size":4,"n_groups":2,"conv_kernel":3,"num_attention_heads":4,"num_key_value_heads":2,"attention_head_dim":8,"rms_norm_eps":1e-5,"max_position_embeddings":64,"tie_word_embeddings":false,"eos_token_id":47}"#;
const MOE_JSON: &str = r#"{"model_type":"nemotron_h","vocab_size":48,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":4,"hybrid_override_pattern":"MEM*","mamba_num_heads":4,"mamba_head_dim":8,"ssm_state_size":4,"n_groups":2,"conv_kernel":4,"mamba_hidden_act":"silu","use_conv_bias":true,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"mlp_hidden_act":"relu2","n_routed_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":32,"n_shared_experts":1,"moe_shared_expert_intermediate_size":64,"routed_scaling_factor":2.5,"norm_topk_prob":true,"n_group":2,"topk_group":1,"norm_eps":1e-5,"layer_norm_epsilon":1e-5,"max_position_embeddings":64,"tie_word_embeddings":false,"bos_token_id":1,"eos_token_id":47}"#;
const LATENT_MOE_JSON: &str = r#"{"model_type":"nemotron_h","vocab_size":48,"hidden_size":64,"intermediate_size":64,"num_hidden_layers":4,"hybrid_override_pattern":"MEM*","mamba_num_heads":8,"mamba_head_dim":8,"ssm_state_size":4,"n_groups":2,"conv_kernel":4,"mamba_hidden_act":"silu","use_conv_bias":true,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"mlp_hidden_act":"relu2","n_routed_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":32,"moe_latent_size":32,"n_shared_experts":1,"moe_shared_expert_intermediate_size":64,"routed_scaling_factor":5.0,"norm_topk_prob":true,"n_group":1,"topk_group":1,"num_nextn_predict_layers":1,"mtp_hybrid_override_pattern":"*E","norm_eps":1e-5,"layer_norm_epsilon":1e-5,"max_position_embeddings":64,"tie_word_embeddings":false,"bos_token_id":1,"eos_token_id":47}"#;

pub(crate) fn fixture_config() -> serde_json::Value {
    serde_json::from_str(BASE_JSON).unwrap()
}

pub(crate) fn hf_shapes(c: &serde_json::Value) -> Vec<(String, Vec<usize>)> {
    let n = |f: &str| Fixture::count(c, f);
    let opt = |f: &str| c.get(f).and_then(|v| v.as_u64()).map(|v| v as usize);
    let flag = |f: &str, d: bool| c.get(f).and_then(|v| v.as_bool()).unwrap_or(d);
    let (vocab, w) = (n("vocab_size"), n("hidden_size"));
    let (mh, mhd) = (n("mamba_num_heads"), n("mamba_head_dim"));
    let (st, grp, krn) = (n("ssm_state_size"), n("n_groups"), n("conv_kernel"));
    let (inner, conv) = (mh * mhd, mh * mhd + 2 * grp * st);
    let (aq, akv) = (n("num_attention_heads"), n("num_key_value_heads"));
    let ad = opt("attention_head_dim")
        .or(opt("head_dim"))
        .unwrap_or(w / aq);
    let mut s = vec![
        ("backbone.embeddings.weight".into(), vec![vocab, w]),
        ("backbone.norm_f.weight".into(), vec![w]),
    ];
    if !flag("tie_word_embeddings", false) {
        s.push(("lm_head.weight".into(), vec![vocab, w]));
    }
    let pat = c["hybrid_override_pattern"].as_str().unwrap();
    for (l, ch) in pat.chars().enumerate() {
        let mut p = |k: &str, d: &[usize]| s.push((format!("backbone.layers.{l}.{k}"), d.to_vec()));
        p("norm.weight", &[w]);
        match ch {
            'M' => {
                p("mixer.in_proj.weight", &[inner + conv + mh, w]);
                p("mixer.conv1d.weight", &[conv, 1, krn]);
                if flag("use_conv_bias", true) {
                    p("mixer.conv1d.bias", &[conv]);
                }
                for k in ["mixer.dt_bias", "mixer.A_log", "mixer.D"] {
                    p(k, &[mh]);
                }
                p("mixer.norm.weight", &[inner]);
                p("mixer.out_proj.weight", &[w, inner]);
            }
            '*' => {
                p("mixer.q_proj.weight", &[aq * ad, w]);
                p("mixer.k_proj.weight", &[akv * ad, w]);
                p("mixer.v_proj.weight", &[akv * ad, w]);
                p("mixer.o_proj.weight", &[w, aq * ad]);
            }
            'E' => {
                let (exps, mi) = (n("n_routed_experts"), n("moe_intermediate_size"));
                let lat = opt("moe_latent_size");
                let ew = lat.unwrap_or(w);
                p("mixer.gate.weight", &[exps, w]);
                p("mixer.gate.e_score_correction_bias", &[exps]);
                if let Some(lat) = lat {
                    p("mixer.fc1_latent_proj.weight", &[lat, w]);
                    p("mixer.fc2_latent_proj.weight", &[w, lat]);
                }
                for e in 0..exps {
                    p(&format!("mixer.experts.{e}.up_proj.weight"), &[mi, ew]);
                    p(&format!("mixer.experts.{e}.down_proj.weight"), &[ew, mi]);
                }
                if opt("n_shared_experts").unwrap_or(1) > 0 {
                    let si = n("moe_shared_expert_intermediate_size");
                    p("mixer.shared_experts.up_proj.weight", &[si, w]);
                    p("mixer.shared_experts.down_proj.weight", &[w, si]);
                }
            }
            _ => {
                let inter = opt("intermediate_size").unwrap_or(0);
                p("mixer.up_proj.weight", &[inter, w]);
                p("mixer.down_proj.weight", &[w, inter]);
            }
        }
    }
    s
}

fn from_json(s: &str) -> Fixture {
    let c: serde_json::Value = serde_json::from_str(s).unwrap();
    Fixture::bf16(c.clone(), hf_shapes(&c))
}

pub(crate) fn fixture() -> Fixture {
    let c = fixture_config();
    Fixture::bf16(c.clone(), hf_shapes(&c))
}
pub(crate) fn moe_fixture() -> Fixture {
    from_json(MOE_JSON)
}
pub(crate) fn latent_moe_fixture() -> Fixture {
    from_json(LATENT_MOE_JSON)
}
