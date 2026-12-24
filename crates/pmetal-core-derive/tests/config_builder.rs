use pmetal_core_derive::ConfigBuilder;

#[derive(Debug, Clone, Default, ConfigBuilder)]
pub struct Options<T: Default + Clone = usize, const N: usize = 4>
where
    T: std::fmt::Debug,
{
    pub r#type: Option<String>,
    pub value: T,
    pub array: Option<[T; N]>,
}

#[test]
fn builder_preserves_generic_declarations_and_raw_identifiers() {
    let builder: OptionsBuilder = Options::builder().r#type("float").value(2).array([1; 4]);
    let options = builder.type_opt(None).build();
    assert_eq!(options.r#type, None);
    assert_eq!(options.value, 2);
    assert_eq!(options.array, Some([1; 4]));
}
