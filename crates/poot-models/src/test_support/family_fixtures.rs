//! The synthetic checkpoints of the shipped families, keyed by [`FamilyKey`].
//!
//! A family's [`crate::registry::FamilyEntry`] is its keys and its builder; its tiny deterministic
//! checkpoints live here, in test support, so a production build compiles none of them. Every
//! shipped family has one row: the registry tests fail on a family without one, and on a row for a
//! family that is not shipped.

use crate::architectures::{
    bert, bloom, deepseek2, deepseek3, deepseek4, deepseek32, gemma2, gemma3, gemma4, glm53_flash,
    gpt_oss, granite, llama, minimax_m2, mpt, nemotron_h, olmo2, olmoe, phi3, qwen2, qwen3,
    qwen3moe, qwen3next, qwen4exp, qwen35, smollm3,
};
use crate::model::FamilyKey;
use crate::registry::Fixture;
use crate::test_support::families;

/// A named extra fixture of a family: `(option name, fixture)`.
pub type FixtureVariant = (&'static str, fn() -> Fixture);

/// One family's checkpoints.
#[derive(Clone, Copy, Debug)]
pub struct FamilyFixtures {
    /// The family the checkpoints belong to.
    pub family: FamilyKey,
    /// The family's base checkpoint.
    pub base: fn() -> Fixture,
    /// More checkpoints of the same family, one per option a key can select (llama's Mixtral
    /// experts, granite's `granitemoe` experts), by name.
    pub variants: &'static [FixtureVariant],
}

const fn row(
    family: FamilyKey,
    base: fn() -> Fixture,
    variants: &'static [FixtureVariant],
) -> FamilyFixtures {
    FamilyFixtures {
        family,
        base,
        variants,
    }
}

/// Every shipped family's checkpoints, in the order of [`crate::registry::SHIPPED`].
pub const FIXTURES: &[FamilyFixtures] = &[
    row(qwen2::model::FAMILY, families::qwen2::fixture, &[]),
    row(
        llama::FAMILY,
        families::llama::fixture,
        &[("mixtral", families::llama::mixtral_fixture)],
    ),
    row(qwen3::FAMILY, families::qwen3::fixture, &[]),
    row(olmo2::FAMILY, families::olmo2::fixture, &[]),
    row(phi3::FAMILY, families::phi3::fixture, &[]),
    row(smollm3::FAMILY, families::smollm3::fixture, &[]),
    row(
        granite::FAMILY,
        families::granite::fixture,
        &[("granitemoe", families::granite::moe_fixture)],
    ),
    row(mpt::FAMILY, families::mpt::fixture, &[]),
    row(bloom::FAMILY, families::bloom::fixture, &[]),
    row(gemma3::FAMILY, families::gemma3::fixture, &[]),
    row(gemma2::FAMILY, families::gemma2::fixture, &[]),
    row(qwen3moe::FAMILY, families::qwen3moe::fixture, &[]),
    row(gpt_oss::FAMILY, families::gpt_oss::fixture, &[]),
    row(olmoe::FAMILY, families::olmoe::fixture, &[]),
    row(
        gemma4::FAMILY,
        families::gemma4::fixture,
        &[("moe", families::gemma4::moe_fixture)],
    ),
    row(
        minimax_m2::FAMILY,
        families::minimax_m2::fixture,
        &[("finetune", families::minimax_m2::finetune_fixture)],
    ),
    row(deepseek2::FAMILY, families::deepseek2::fixture, &[]),
    row(deepseek3::FAMILY, families::deepseek3::fixture, &[]),
    row(deepseek32::FAMILY, families::deepseek32::fixture, &[]),
    row(
        nemotron_h::FAMILY,
        families::nemotron_h::fixture,
        &[
            ("nemotron_h_moe", families::nemotron_h::moe_fixture),
            ("latent_moe", families::nemotron_h::latent_moe_fixture),
        ],
    ),
    row(
        deepseek4::FAMILY,
        families::deepseek4::fixture,
        &[("finetune", families::deepseek4::finetune_fixture)],
    ),
    row(
        bert::FAMILY,
        families::bert::fixture,
        &[("cross_encoder", families::bert::cross_encoder_fixture)],
    ),
    row(
        crate::multimodal::idefics3::FAMILY,
        families::idefics3::fixture,
        &[],
    ),
    row(qwen3next::FAMILY, families::qwen3next::fixture, &[]),
    row(
        qwen35::FAMILY,
        families::qwen35::fixture,
        &[
            ("text", families::qwen35::fixture_text),
            ("fp8", families::qwen35::fixture_fp8),
            ("finetune", families::qwen35::finetune_fixture),
        ],
    ),
    row(
        qwen4exp::FAMILY,
        families::qwen4exp::fixture,
        &[
            ("packed", families::qwen4exp::packed_fixture),
            ("finetune", families::qwen4exp::finetune_fixture),
            ("mtp", families::qwen4exp::mtp_fixture),
        ],
    ),
    row(
        glm53_flash::FAMILY,
        families::glm53_flash::fixture,
        &[("finetune", families::glm53_flash::finetune_fixture)],
    ),
    row(qwen2::model::VL_FAMILY, families::qwen_vl::fixture, &[]),
];

/// `family`'s checkpoints.
///
/// # Panics
/// When `family` has no row in [`FIXTURES`]: a shipped family needs one.
#[track_caller]
pub fn of(family: FamilyKey) -> &'static FamilyFixtures {
    FIXTURES
        .iter()
        .find(|fixtures| fixtures.family == family)
        .unwrap_or_else(|| panic!("no fixture row for family {family}: add it to FIXTURES"))
}

/// `family`'s base checkpoint.
#[track_caller]
pub fn base(family: FamilyKey) -> Fixture {
    (of(family).base)()
}

/// `family`'s checkpoint for option `name`.
///
/// # Panics
/// When the family has no such option.
#[track_caller]
pub fn variant(family: FamilyKey, name: &str) -> Fixture {
    let fixtures = of(family);
    let (_, make) = fixtures
        .variants
        .iter()
        .find(|(variant, _)| *variant == name)
        .unwrap_or_else(|| panic!("family {family} has no fixture variant {name:?}"));
    make()
}
