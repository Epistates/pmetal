use pmetal_core::JobSpec;

#[derive(JobSpec, Default)]
#[spec(kind = "Train", subcommand = "t")]
struct S {
    #[job(label = "L", group = "G", visible_when = "nope == true")]
    f: String,
}

fn main() {}
