use pmetal_core::JobSpec;

#[derive(JobSpec, Default)]
#[spec(kind = "Train", subcommand = "t")]
struct S {
    #[job(skip_descriptor, min = 1)]
    f: u32,
}

fn main() {}
