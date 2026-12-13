//! Verifies that `docs/models/supported.md` stays in sync with `ModelArchitecture`
//! and `resolve::supported_model_types()`.

use std::path::Path;

use pmetal_models::dispatcher::ModelArchitecture;
use pmetal_models::resolve::supported_model_types;

#[test]
fn docs_supported_md_lists_every_architecture_and_model_type() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let doc_path = manifest_dir.join("../../docs/models/supported.md");
    let doc = std::fs::read_to_string(&doc_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", doc_path.display()));

    // Check every variant in `ModelArchitecture::ALL` appears in the doc.
    for arch in ModelArchitecture::ALL {
        let ident = arch.identifier();
        let needle = format!("`{ident}`");
        assert!(
            doc.contains(&needle),
            "docs/models/supported.md is missing architecture identifier {needle}"
        );
    }

    for &(model_type, _arch) in supported_model_types() {
        let direct = format!("`{model_type}`");
        let text_shorthand = model_type
            .strip_suffix("_text")
            .is_some_and(|base| doc.contains(&format!("`{base}`")) && doc.contains("`_text`"));
        assert!(
            doc.contains(&direct) || text_shorthand,
            "docs/models/supported.md is missing supported model_type {direct}"
        );
    }
}
