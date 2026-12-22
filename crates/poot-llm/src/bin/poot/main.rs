//! `poot`: the command line over the driver. One binary, one `--backend` parser, three commands:
//! `generate` (text from a prompt), `caption` (an image through a vision-language model) and `embed`
//! (sentence embeddings and reranking).

mod caption;
mod embed;
mod generate;

use anyhow::Result;
use clap::parser::ValueSource;
use clap::{
    Arg, ArgAction, ArgMatches, Args, Command as ClapCommand, FromArgMatches, Parser, Subcommand,
};
use poot_executor::Executor;
use poot_llm::driver::error::DriverError;
use poot_llm::driver::{BackendChoice, HostedResidency};
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(name = "poot", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Generate text from a prompt, or hold a conversation.
    Generate(generate::Args),
    /// Caption an image with a vision-language model.
    Caption(caption::Args),
    /// Sentence embeddings and reranking with an encoder.
    Embed(embed::Args),
}

/// CLI flags governing off-device hosted weight-table residency (`--hosted-weights` and `--low-ram`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HostedWeightsArgs {
    residency: HostedResidency,
}

impl HostedWeightsArgs {
    pub(crate) const fn residency(self) -> HostedResidency {
        self.residency
    }
}

impl FromArgMatches for HostedWeightsArgs {
    fn from_arg_matches(matches: &ArgMatches) -> std::result::Result<Self, clap::Error> {
        let explicit = (matches.value_source("hosted_weights") == Some(ValueSource::CommandLine))
            .then(|| {
                *matches
                    .get_one::<HostedResidency>("hosted_weights")
                    .expect("hosted_weights has a default value")
            });
        let low_ram = matches.get_flag("low_ram");
        HostedResidency::resolve_cli(explicit, low_ram)
            .map(|residency| Self { residency })
            .map_err(|err| clap::Error::raw(clap::error::ErrorKind::ArgumentConflict, err))
    }

    fn update_from_arg_matches(
        &mut self,
        matches: &ArgMatches,
    ) -> std::result::Result<(), clap::Error> {
        *self = Self::from_arg_matches(matches)?;
        Ok(())
    }
}

impl Args for HostedWeightsArgs {
    fn augment_args(cmd: ClapCommand) -> ClapCommand {
        cmd.arg(
            Arg::new("hosted_weights")
                .long("hosted-weights")
                .value_name("POLICY")
                .default_value("auto")
                .value_parser(clap::value_parser!(HostedResidency))
                .help("How off-device hosted weight tables use host memory: auto, resident or stream"),
        )
        .arg(
            Arg::new("low_ram")
                .long("low-ram")
                .action(ArgAction::SetTrue)
                .help("Shorthand for --hosted-weights stream: keep off-device hosted weight tables out of resident host memory"),
        )
    }

    fn augment_args_for_update(cmd: ClapCommand) -> ClapCommand {
        Self::augment_args(cmd)
    }
}

/// The device and off-device hosted-table residency a command runs with.
#[derive(Debug, Args)]
pub(crate) struct DeviceArgs {
    /// The device: wgpu, rocm, ptx, vulkan, vpu or xdna (an NPU, in a build with its feature), or auto (PTX
    /// if a CUDA device opens, else ROCm if an HSA GPU agent opens, else wgpu).
    #[arg(long, default_value_t = BackendChoice::Auto)]
    pub(crate) backend: BackendChoice,
    #[command(flatten)]
    pub(crate) hosted: HostedWeightsArgs,
}

impl DeviceArgs {
    pub(crate) fn open_executor(&self) -> std::result::Result<Box<dyn Executor>, DriverError> {
        let mut executor = poot_llm::driver::open_executor(self.backend)?;
        executor.set_hosted_residency(self.hosted.residency());
        Ok(executor)
    }
}

fn main() -> Result<()> {
    poot_llm::driver::report_launch_environment(|name| std::env::var(name).ok());
    let cli = Cli::parse();
    let verbose = matches!(&cli.command, Command::Generate(args) if args.verbose());
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| if verbose { "info" } else { "warn" }.into()),
        )
        .init();
    match cli.command {
        Command::Generate(args) => generate::run(args),
        Command::Caption(args) => caption::run(args),
        Command::Embed(args) => embed::run(args),
    }
}
