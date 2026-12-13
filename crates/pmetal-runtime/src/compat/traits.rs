use super::{
    Array, Buffer, Exception, FlattenedModuleParam, ModuleParamMut, ModuleParamRef,
    ModuleParameters, NestedValue, Param,
};

// ── ModuleParametersExt ───────────────────────────────────────────────────────

/// Extension trait adding convenience methods to `ModuleParameters`.
pub trait ModuleParametersExt: ModuleParameters {
    /// Flatten all parameters into an owned `FlattenedModuleParam`.
    ///
    /// Arrays are cloned (ref-count bump only — no data copy) to avoid
    /// lifetime constraints from the intermediate nested-value tree.
    fn flatten_params(&self) -> FlattenedModuleParam {
        let tree = self.parameters();
        let mut out = FlattenedModuleParam::new();
        super::flatten_nested_ref_owned(&tree, "", &mut out);
        out
    }

    /// Flatten only the trainable parameters.
    ///
    /// For an adapted model this is the adapter set and nothing else, which is
    /// exactly what an optimizer should be handed.
    fn flatten_trainable_params(&self) -> FlattenedModuleParam {
        let tree = self.trainable_parameters();
        let mut out = FlattenedModuleParam::new();
        super::flatten_nested_ref_owned(&tree, "", &mut out);
        out
    }

    /// Flatten all mutable parameters into a `BTreeMap<String, &mut Array>`.
    ///
    /// Used by weight loaders that need to assign tensors by name.
    fn flatten_params_mut(&mut self) -> std::collections::BTreeMap<String, &mut Array> {
        let tree = self.parameters_mut();
        let mut out: std::collections::BTreeMap<String, &mut Array> =
            std::collections::BTreeMap::new();
        super::flatten_nested_mut_owned(tree, "", &mut out);
        out
    }

    /// Evaluate all parameters (materialise lazy computation graph).
    fn eval(&self) -> Result<(), Exception> {
        let p = self.parameters();
        super::eval_params(p)
    }
}

/// Blanket impl — any `ModuleParameters` gets `ModuleParametersExt` for free.
impl<T: ModuleParameters> ModuleParametersExt for T {}

// ── Parameter trait ────────────────────────────────────────────────────────────

/// Helper trait used by `impl_module_params!` macro to collect arrays.
///
/// Implements the visitor pattern over compat's `NestedValue` parameter trees.
pub trait Parameter {
    /// Insert borrowed array references into the `ModuleParamRef` map.
    fn collect_params<'a>(&'a self, key: &str, out: &mut ModuleParamRef<'a>);

    /// Insert only the *trainable* leaves.
    ///
    /// A leaf is always trainable; a nested module decides for itself, which is
    /// how an adapted `Linear` reports its adapter and withholds its frozen
    /// weight. Without this the recursion would collect everything and a LoRA
    /// run would hand the whole model to the optimizer.
    fn collect_trainable_params<'a>(&'a self, key: &str, out: &mut ModuleParamRef<'a>) {
        self.collect_params(key, out);
    }
    /// Insert mutable array references into the `ModuleParamMut` map.
    fn collect_params_mut<'a>(&'a mut self, key: &str, out: &mut ModuleParamMut<'a>);
    /// Count leaf arrays.
    fn count_params(&self) -> usize;
    /// Freeze this parameter (and any nested parameters when `recursive` is true).
    fn freeze_params(&mut self, _recursive: bool) {}
    /// Unfreeze this parameter (and any nested parameters when `recursive` is true).
    fn unfreeze_params(&mut self, _recursive: bool) {}
    /// `Some(true)` if all freezable parameters here are frozen, `Some(false)` if any
    /// is unfrozen, `None` if there are no freezable parameters.
    fn all_params_frozen(&self) -> Option<bool> {
        None
    }
    /// `Some(true)` if any freezable parameter here is frozen, `Some(false)` if all
    /// are unfrozen, `None` if there are no freezable parameters.
    fn any_param_frozen(&self) -> Option<bool> {
        None
    }
}

/// Fold helper for combining `all_frozen` across child fields.
#[doc(hidden)]
pub fn combine_all_frozen(acc: Option<bool>, next: Option<bool>) -> Option<bool> {
    match (acc, next) {
        (Some(a), Some(b)) => Some(a && b),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

/// Fold helper for combining `any_frozen` across child fields.
#[doc(hidden)]
pub fn combine_any_frozen(acc: Option<bool>, next: Option<bool>) -> Option<bool> {
    match (acc, next) {
        (Some(a), Some(b)) => Some(a || b),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

// Param<Array> — contributes one leaf; excluded from trainable_parameters when frozen.
impl Parameter for Param<Array> {
    fn collect_params<'a>(&'a self, key: &str, out: &mut ModuleParamRef<'a>) {
        out.insert(std::rc::Rc::from(key), NestedValue::Value(&self.value));
    }
    fn collect_trainable_params<'a>(&'a self, key: &str, out: &mut ModuleParamRef<'a>) {
        if !self.is_frozen {
            out.insert(std::rc::Rc::from(key), NestedValue::Value(&self.value));
        }
    }
    fn collect_params_mut<'a>(&'a mut self, key: &str, out: &mut ModuleParamMut<'a>) {
        out.insert(std::rc::Rc::from(key), NestedValue::Value(&mut self.value));
    }
    fn count_params(&self) -> usize {
        1
    }
    fn freeze_params(&mut self, _recursive: bool) {
        self.is_frozen = true;
    }
    fn unfreeze_params(&mut self, _recursive: bool) {
        self.is_frozen = false;
    }
    fn all_params_frozen(&self) -> Option<bool> {
        Some(self.is_frozen)
    }
    fn any_param_frozen(&self) -> Option<bool> {
        Some(self.is_frozen)
    }
}

// Buffer — one leaf, loaded and saved, never trainable
impl Parameter for Buffer {
    fn collect_params<'a>(&'a self, key: &str, out: &mut ModuleParamRef<'a>) {
        out.insert(std::rc::Rc::from(key), NestedValue::Value(&self.0));
    }
    fn collect_trainable_params<'a>(&'a self, _key: &str, _out: &mut ModuleParamRef<'a>) {}
    fn collect_params_mut<'a>(&'a mut self, key: &str, out: &mut ModuleParamMut<'a>) {
        out.insert(std::rc::Rc::from(key), NestedValue::Value(&mut self.0));
    }
    fn count_params(&self) -> usize {
        1
    }
}

impl VisitLinears for Buffer {
    fn visit_linears_mut(
        &mut self,
        _prefix: &str,
        _f: &mut dyn FnMut(&str, &mut super::layers::Linear),
    ) {
    }
}

// Param<Option<Array>> — contributes one leaf only when Some; excluded from trainable when frozen.
impl Parameter for Param<Option<Array>> {
    fn collect_params<'a>(&'a self, key: &str, out: &mut ModuleParamRef<'a>) {
        if let Some(ref arr) = self.value {
            out.insert(std::rc::Rc::from(key), NestedValue::Value(arr));
        }
    }
    fn collect_trainable_params<'a>(&'a self, key: &str, out: &mut ModuleParamRef<'a>) {
        if !self.is_frozen
            && let Some(ref arr) = self.value
        {
            out.insert(std::rc::Rc::from(key), NestedValue::Value(arr));
        }
    }
    fn collect_params_mut<'a>(&'a mut self, key: &str, out: &mut ModuleParamMut<'a>) {
        if let Some(ref mut arr) = self.value {
            out.insert(std::rc::Rc::from(key), NestedValue::Value(arr));
        }
    }
    fn count_params(&self) -> usize {
        if self.value.is_some() { 1 } else { 0 }
    }
    fn freeze_params(&mut self, _recursive: bool) {
        self.is_frozen = true;
    }
    fn unfreeze_params(&mut self, _recursive: bool) {
        self.is_frozen = false;
    }
    fn all_params_frozen(&self) -> Option<bool> {
        self.value.as_ref().map(|_| self.is_frozen)
    }
    fn any_param_frozen(&self) -> Option<bool> {
        self.value.as_ref().map(|_| self.is_frozen)
    }
}

// A plain Array field (no Param wrapper) — contributes one leaf
impl Parameter for Array {
    fn collect_params<'a>(&'a self, key: &str, out: &mut ModuleParamRef<'a>) {
        out.insert(std::rc::Rc::from(key), NestedValue::Value(self));
    }
    fn collect_params_mut<'a>(&'a mut self, key: &str, out: &mut ModuleParamMut<'a>) {
        out.insert(std::rc::Rc::from(key), NestedValue::Value(self));
    }
    fn count_params(&self) -> usize {
        1
    }
}

// Option<Array> — contributes a leaf only when Some
impl Parameter for Option<Array> {
    fn collect_params<'a>(&'a self, key: &str, out: &mut ModuleParamRef<'a>) {
        if let Some(ref arr) = *self {
            out.insert(std::rc::Rc::from(key), NestedValue::Value(arr));
        }
    }
    fn collect_params_mut<'a>(&'a mut self, key: &str, out: &mut ModuleParamMut<'a>) {
        if let Some(ref mut arr) = *self {
            out.insert(std::rc::Rc::from(key), NestedValue::Value(arr));
        }
    }
    fn count_params(&self) -> usize {
        if self.is_some() { 1 } else { 0 }
    }
}

// Vec<Array>
impl Parameter for Vec<Array> {
    fn collect_params<'a>(&'a self, key: &str, out: &mut ModuleParamRef<'a>) {
        for (i, arr) in self.iter().enumerate() {
            let k = format!("{key}.{i}");
            out.insert(std::rc::Rc::from(k.as_str()), NestedValue::Value(arr));
        }
    }
    fn collect_params_mut<'a>(&'a mut self, key: &str, out: &mut ModuleParamMut<'a>) {
        for (i, arr) in self.iter_mut().enumerate() {
            let k = format!("{key}.{i}");
            out.insert(std::rc::Rc::from(k.as_str()), NestedValue::Value(arr));
        }
    }
    fn count_params(&self) -> usize {
        self.len()
    }
}

// Sub-modules implementing ModuleParameters are promoted into nested maps.
// We achieve this via a blanket impl over ModuleParameters that is lower priority
// than the concrete impls above; we use a newtype trick via a secondary trait.

/// Marker: any T: ModuleParameters can be used as a nested param group.
pub trait NestedParam: ModuleParameters {}
impl<T: ModuleParameters + ?Sized> NestedParam for T {}

impl<T: ModuleParameters> Parameter for T
where
    // Constrain so concrete impls (Param<Array> etc.) take priority via orphan rules.
    // This works because Param<T>, Array, etc. do NOT implement ModuleParameters.
    T: NestedParam,
{
    fn collect_params<'a>(&'a self, key: &str, out: &mut ModuleParamRef<'a>) {
        let sub = self.parameters();
        if sub.is_empty() {
            return;
        }
        out.insert(std::rc::Rc::from(key), NestedValue::Map(sub));
    }

    fn collect_trainable_params<'a>(&'a self, key: &str, out: &mut ModuleParamRef<'a>) {
        let sub = self.trainable_parameters();
        if sub.is_empty() {
            return;
        }
        out.insert(std::rc::Rc::from(key), NestedValue::Map(sub));
    }

    fn collect_params_mut<'a>(&'a mut self, key: &str, out: &mut ModuleParamMut<'a>) {
        let sub = self.parameters_mut();
        if sub.is_empty() {
            return;
        }
        out.insert(std::rc::Rc::from(key), NestedValue::Map(sub));
    }

    fn count_params(&self) -> usize {
        self.num_parameters()
    }

    fn freeze_params(&mut self, recursive: bool) {
        if recursive {
            self.freeze_parameters(recursive);
        }
    }

    fn unfreeze_params(&mut self, recursive: bool) {
        if recursive {
            self.unfreeze_parameters(recursive);
        }
    }

    fn all_params_frozen(&self) -> Option<bool> {
        self.all_frozen()
    }

    fn any_param_frozen(&self) -> Option<bool> {
        self.any_frozen()
    }
}

// ── VisitLinears trait ────────────────────────────────────────────────────────

/// Walk every [`Linear`](super::layers::Linear) in a module tree, handing each one its
/// dotted path.
///
/// This is the Rust stand-in for PyTorch's `named_modules()`, and it exists for
/// the same reason PEFT needs it: attaching adapters is a pass over a
/// *built* model, not a decision the architecture makes when it is constructed.
/// `ModuleParameters` cannot serve — it flattens to `Array` leaves, and by the
/// time you have the arrays you have lost the layer they belong to.
///
/// `impl_module_params!` generates this alongside `ModuleParameters`, so every
/// architecture in the workspace is walkable without touching its source.
pub trait VisitLinears {
    /// Call `f` for each `Linear` reachable from here, deepest path last.
    fn visit_linears_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut super::layers::Linear),
    );

    /// Call `f` for each `Embedding` reachable from here, deepest path last.
    /// A loader that keeps a quantized table packed puts it there.
    fn visit_embeddings_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut super::layers::Embedding),
    ) {
        let _ = (prefix, f);
    }

    /// Call `f` for each stacked expert projection reachable from here, with
    /// its path and the number of experts a token is routed to. The routed
    /// experts of a mixture-of-experts layer are stacked `[experts, out, in]`
    /// weights read by gather matmuls, not `Linear`s, so
    /// [`visit_linears_mut`](Self::visit_linears_mut) does not reach them. A
    /// layer that holds them passes its own `top_k`; everything else passes
    /// the one it was given on.
    fn visit_experts_mut(
        &mut self,
        prefix: &str,
        top_k: usize,
        f: &mut dyn FnMut(&str, usize, &mut crate::nn::moe::Linear),
    ) {
        let _ = (prefix, top_k, f);
    }
}

/// Join a parent path and a field name, skipping the separator at the root.
pub fn child_path(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}

impl VisitLinears for super::layers::Linear {
    fn visit_linears_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut super::layers::Linear),
    ) {
        f(prefix, self);
    }
}

// Parameter leaves hold arrays, never layers, so the walk stops here.
impl VisitLinears for Array {
    fn visit_linears_mut(
        &mut self,
        _prefix: &str,
        _f: &mut dyn FnMut(&str, &mut super::layers::Linear),
    ) {
    }
}

impl<T> VisitLinears for Param<T> {
    fn visit_linears_mut(
        &mut self,
        _prefix: &str,
        _f: &mut dyn FnMut(&str, &mut super::layers::Linear),
    ) {
    }
}

impl<T: VisitLinears> VisitLinears for Option<T> {
    fn visit_linears_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut super::layers::Linear),
    ) {
        if let Some(inner) = self {
            inner.visit_linears_mut(prefix, f);
        }
    }

    fn visit_embeddings_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut super::layers::Embedding),
    ) {
        if let Some(inner) = self {
            inner.visit_embeddings_mut(prefix, f);
        }
    }

    fn visit_experts_mut(
        &mut self,
        prefix: &str,
        top_k: usize,
        f: &mut dyn FnMut(&str, usize, &mut crate::nn::moe::Linear),
    ) {
        if let Some(inner) = self {
            inner.visit_experts_mut(prefix, top_k, f);
        }
    }
}

impl<T: VisitLinears> VisitLinears for Box<T> {
    fn visit_linears_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut super::layers::Linear),
    ) {
        (**self).visit_linears_mut(prefix, f);
    }

    fn visit_embeddings_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut super::layers::Embedding),
    ) {
        (**self).visit_embeddings_mut(prefix, f);
    }

    fn visit_experts_mut(
        &mut self,
        prefix: &str,
        top_k: usize,
        f: &mut dyn FnMut(&str, usize, &mut crate::nn::moe::Linear),
    ) {
        (**self).visit_experts_mut(prefix, top_k, f);
    }
}

/// Indexed like a checkpoint key: `layers.0.self_attn.q_proj`.
impl<T: VisitLinears> VisitLinears for Vec<T> {
    fn visit_linears_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut super::layers::Linear),
    ) {
        for (i, item) in self.iter_mut().enumerate() {
            item.visit_linears_mut(&child_path(prefix, &i.to_string()), f);
        }
    }

    fn visit_embeddings_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut super::layers::Embedding),
    ) {
        for (i, item) in self.iter_mut().enumerate() {
            item.visit_embeddings_mut(&child_path(prefix, &i.to_string()), f);
        }
    }

    fn visit_experts_mut(
        &mut self,
        prefix: &str,
        top_k: usize,
        f: &mut dyn FnMut(&str, usize, &mut crate::nn::moe::Linear),
    ) {
        for (i, item) in self.iter_mut().enumerate() {
            item.visit_experts_mut(&child_path(prefix, &i.to_string()), top_k, f);
        }
    }
}

// ── impl_module_params! macro ────────────────────────────────────────────────

/// Implement `ModuleParameters` for a struct.
///
/// Usage:
/// ```
/// use pmetal_runtime::compat::{Array, ModuleParameters, Param};
/// use pmetal_runtime::impl_module_params;
///
/// struct MyStruct {
///     field1: Param<Array>,
///     field2: Param<Array>,
/// }
/// impl_module_params!(MyStruct; field1, field2);
///
/// let s = MyStruct {
///     field1: Param::new(Array::from_slice(&[1.0f32, 2.0], &[2])),
///     field2: Param::new(Array::from_slice(&[3.0f32, 4.0], &[2])),
/// };
/// assert_eq!(s.num_parameters(), 2);
/// ```
///
/// The macro inserts every listed field into the parameter tree.  Only fields
/// that implement `Parameter` (i.e., `Param<Array>`, `Param<Option<Array>>`,
/// bare `Array`, or nested `ModuleParameters` types) contribute leaf entries.
/// Fields that don't implement `Parameter` should not be listed.
#[macro_export]
macro_rules! impl_module_params {
    ($ty:ty ; $($field:ident),* $(,)?) => {
        impl $crate::compat::ModuleParameters for $ty {
            fn num_parameters(&self) -> usize {
                0 $( + $crate::compat::Parameter::count_params(&self.$field) )*
            }

            fn parameters(&self) -> $crate::compat::ModuleParamRef<'_> {
                #[allow(unused_mut)] // a parameter-free layer lists no fields
                let mut out = ::std::collections::BTreeMap::new();
                $( $crate::compat::Parameter::collect_params(&self.$field, stringify!($field), &mut out); )*
                out
            }

            fn trainable_parameters(&self) -> $crate::compat::ModuleParamRef<'_> {
                #[allow(unused_mut)] // a parameter-free layer lists no fields
                let mut out = ::std::collections::BTreeMap::new();
                $( $crate::compat::Parameter::collect_trainable_params(&self.$field, stringify!($field), &mut out); )*
                out
            }

            fn parameters_mut(&mut self) -> $crate::compat::ModuleParamMut<'_> {
                #[allow(unused_mut)] // a parameter-free layer lists no fields
                let mut out = ::std::collections::BTreeMap::new();
                $( $crate::compat::Parameter::collect_params_mut(&mut self.$field, stringify!($field), &mut out); )*
                out
            }

            fn freeze_parameters(&mut self, recursive: bool) {
                let _ = recursive;
                $( $crate::compat::Parameter::freeze_params(&mut self.$field, recursive); )*
            }

            fn unfreeze_parameters(&mut self, recursive: bool) {
                let _ = recursive;
                $( $crate::compat::Parameter::unfreeze_params(&mut self.$field, recursive); )*
            }

            fn all_frozen(&self) -> Option<bool> {
                #[allow(unused_mut)]
                let mut acc = None;
                $( acc = $crate::compat::combine_all_frozen(acc, $crate::compat::Parameter::all_params_frozen(&self.$field)); )*
                acc
            }

            fn any_frozen(&self) -> Option<bool> {
                #[allow(unused_mut)]
                let mut acc = None;
                $( acc = $crate::compat::combine_any_frozen(acc, $crate::compat::Parameter::any_param_frozen(&self.$field)); )*
                acc
            }
        }

        impl $crate::compat::VisitLinears for $ty {
            fn visit_linears_mut(
                &mut self,
                prefix: &str,
                f: &mut dyn ::std::ops::FnMut(&str, &mut $crate::compat::Linear),
            ) {
                // A module with no fields (a parameter-free layer) uses neither.
                let _ = (&prefix, &f);
                $(
                    $crate::compat::VisitLinears::visit_linears_mut(
                        &mut self.$field,
                        &$crate::compat::child_path(prefix, stringify!($field)),
                        f,
                    );
                )*
            }

            fn visit_embeddings_mut(
                &mut self,
                prefix: &str,
                f: &mut dyn ::std::ops::FnMut(&str, &mut $crate::compat::Embedding),
            ) {
                let _ = (&prefix, &f);
                $(
                    $crate::compat::VisitLinears::visit_embeddings_mut(
                        &mut self.$field,
                        &$crate::compat::child_path(prefix, stringify!($field)),
                        f,
                    );
                )*
            }

            fn visit_experts_mut(
                &mut self,
                prefix: &str,
                top_k: usize,
                f: &mut dyn ::std::ops::FnMut(&str, usize, &mut $crate::nn::moe::Linear),
            ) {
                let _ = (&prefix, &top_k, &f);
                $(
                    $crate::compat::VisitLinears::visit_experts_mut(
                        &mut self.$field,
                        &$crate::compat::child_path(prefix, stringify!($field)),
                        top_k,
                        f,
                    );
                )*
            }
        }
    };

    // Variant with generics: impl_module_params!(MyStruct<T> where T: Foo; field1, field2)
    ($ty:ty ; $($field:ident),* $(,)? ; where $($bound:tt)*) => {
        impl $crate::compat::ModuleParameters for $ty where $($bound)* {
            fn num_parameters(&self) -> usize {
                0 $( + $crate::compat::Parameter::count_params(&self.$field) )*
            }

            fn parameters(&self) -> $crate::compat::ModuleParamRef<'_> {
                #[allow(unused_mut)] // a parameter-free layer lists no fields
                let mut out = ::std::collections::BTreeMap::new();
                $( $crate::compat::Parameter::collect_params(&self.$field, stringify!($field), &mut out); )*
                out
            }

            fn trainable_parameters(&self) -> $crate::compat::ModuleParamRef<'_> {
                #[allow(unused_mut)] // a parameter-free layer lists no fields
                let mut out = ::std::collections::BTreeMap::new();
                $( $crate::compat::Parameter::collect_trainable_params(&self.$field, stringify!($field), &mut out); )*
                out
            }

            fn parameters_mut(&mut self) -> $crate::compat::ModuleParamMut<'_> {
                #[allow(unused_mut)] // a parameter-free layer lists no fields
                let mut out = ::std::collections::BTreeMap::new();
                $( $crate::compat::Parameter::collect_params_mut(&mut self.$field, stringify!($field), &mut out); )*
                out
            }

            fn freeze_parameters(&mut self, recursive: bool) {
                let _ = recursive;
                $( $crate::compat::Parameter::freeze_params(&mut self.$field, recursive); )*
            }

            fn unfreeze_parameters(&mut self, recursive: bool) {
                let _ = recursive;
                $( $crate::compat::Parameter::unfreeze_params(&mut self.$field, recursive); )*
            }

            fn all_frozen(&self) -> Option<bool> {
                #[allow(unused_mut)]
                let mut acc = None;
                $( acc = $crate::compat::combine_all_frozen(acc, $crate::compat::Parameter::all_params_frozen(&self.$field)); )*
                acc
            }

            fn any_frozen(&self) -> Option<bool> {
                #[allow(unused_mut)]
                let mut acc = None;
                $( acc = $crate::compat::combine_any_frozen(acc, $crate::compat::Parameter::any_param_frozen(&self.$field)); )*
                acc
            }
        }

        impl $crate::compat::VisitLinears for $ty where $($bound)* {
            fn visit_linears_mut(
                &mut self,
                prefix: &str,
                f: &mut dyn ::std::ops::FnMut(&str, &mut $crate::compat::Linear),
            ) {
                // A module with no fields (a parameter-free layer) uses neither.
                let _ = (&prefix, &f);
                $(
                    $crate::compat::VisitLinears::visit_linears_mut(
                        &mut self.$field,
                        &$crate::compat::child_path(prefix, stringify!($field)),
                        f,
                    );
                )*
            }

            fn visit_embeddings_mut(
                &mut self,
                prefix: &str,
                f: &mut dyn ::std::ops::FnMut(&str, &mut $crate::compat::Embedding),
            ) {
                let _ = (&prefix, &f);
                $(
                    $crate::compat::VisitLinears::visit_embeddings_mut(
                        &mut self.$field,
                        &$crate::compat::child_path(prefix, stringify!($field)),
                        f,
                    );
                )*
            }

            fn visit_experts_mut(
                &mut self,
                prefix: &str,
                top_k: usize,
                f: &mut dyn ::std::ops::FnMut(&str, usize, &mut $crate::nn::moe::Linear),
            ) {
                let _ = (&prefix, &top_k, &f);
                $(
                    $crate::compat::VisitLinears::visit_experts_mut(
                        &mut self.$field,
                        &$crate::compat::child_path(prefix, stringify!($field)),
                        top_k,
                        f,
                    );
                )*
            }
        }
    };
}
