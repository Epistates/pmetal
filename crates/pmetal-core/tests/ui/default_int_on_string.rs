use pmetal_core::JobSpec;

#[derive(JobSpec, Default)]
#[spec(kind = "Train", subcommand = "t")]
struct S {
    #[job(label = "L", group = "G", default_int = 1)]
    f: String,
}

fn main() {}
