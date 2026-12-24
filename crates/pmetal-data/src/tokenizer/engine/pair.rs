//! Paired inputs for cross-encoders. Keep query, framing and segment IDs intact.

use super::{Backend, EncodeOptions, Result, Tokenizer, error};

impl Tokenizer {
    /// Encode a query and document with the checkpoint's pair template.
    ///
    /// Returns unpadded (token IDs, token type IDs). Only the document is
    /// right-truncated, first to `max_document_tokens` and then to the remaining
    /// space in `max_total_tokens`. Use `usize::MAX` for an unlimited cap.
    /// Returns an error if there is no room for a document token.
    pub fn encode_pair_bounded(
        &self,
        query: &str,
        document: &str,
        max_document_tokens: usize,
        max_total_tokens: usize,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        self.encode_pairs_bounded(query, &[document], max_document_tokens, max_total_tokens)?
            .pop()
            .ok_or_else(|| error("missing encoded pair"))
    }

    /// Encode a shared query once, returning bounded pairs in document order.
    pub fn encode_pairs_bounded(
        &self,
        query: &str,
        documents: &[impl AsRef<str>],
        max_document_tokens: usize,
        max_total_tokens: usize,
    ) -> Result<Vec<(Vec<u32>, Vec<u32>)>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let budget = |fixed: usize| {
            let available = max_total_tokens
                .saturating_sub(fixed)
                .min(max_document_tokens);
            if available == 0 {
                return Err(error("reranking query leaves no room for the document"));
            }
            Ok(available)
        };
        match &self.inner.backend {
            Backend::Legacy(tokenizer) => {
                use tokenizers_legacy::{PostProcessor, processors::PostProcessorWrapper};
                // Encode raw inputs before applying the pair template exactly once.
                // Avoid saved padding and longest-first truncation.
                let raw = self
                    .inner
                    .unbounded_legacy
                    .get_or_init(|| {
                        let mut raw = tokenizer.clone();
                        raw.with_padding(None);
                        raw.with_truncation(None).map_err(|e| e.to_string())?;
                        raw.with_post_processor(None::<PostProcessorWrapper>);
                        Ok(raw)
                    })
                    .as_deref()
                    .map_err(error)?;
                let query = raw.encode_fast(query, false).map_err(error)?;
                budget(query.len())?;
                documents
                    .iter()
                    .map(|doc| {
                        let mut document = raw.encode_fast(doc.as_ref(), false).map_err(error)?;
                        let Some(processor) = tokenizer.get_post_processor() else {
                            let mut ids = query.get_ids().to_vec();
                            let mut types = vec![0; ids.len()];
                            ids.extend(document.get_ids().iter().take(budget(ids.len())?));
                            types.resize(ids.len(), 1);
                            return Ok((ids, types));
                        };
                        document.set_type_ids(vec![1; document.len()]);
                        let row = processor
                            .process(query.clone(), Some(document), true)
                            .map_err(error)?;
                        // Segment IDs are all zero for RoBERTa. Sequence membership
                        // still distinguishes the document from both separators.
                        let sequences = row.get_sequence_ids();
                        let n_doc = sequences.iter().filter(|&&seq| seq == Some(1)).count();
                        let mut remaining = budget(row.len() - n_doc)?;
                        let capacity = row.len() - n_doc + remaining.min(n_doc);
                        let mut ids = Vec::with_capacity(capacity);
                        let mut types = Vec::with_capacity(capacity);
                        for ((&id, &ty), seq) in
                            row.get_ids().iter().zip(row.get_type_ids()).zip(sequences)
                        {
                            if seq == Some(1) {
                                if remaining == 0 {
                                    continue;
                                }
                                remaining -= 1;
                            }
                            ids.push(id);
                            types.push(ty);
                        }
                        Ok((ids, types))
                    })
                    .collect()
            }
            Backend::Canonical {
                tokenizer, prepend, ..
            } => {
                // Tokenizers 1.0 has no sequence ranges. Encode both sides in
                // bounded batches and apply its pair template after sizing each document.
                let options = EncodeOptions::default().with_add_special_tokens(false);
                let query_rows = tokenizer
                    .encode(vec![query], &options)
                    .wait()
                    .map_err(error)?;
                let template = tokenizer.get_post_processor().pair();
                let query = query_rows[0].ids();
                let fixed = query.len() + template.n_special() + usize::from(prepend.is_some());
                let available = budget(fixed)?;
                let mut result = Vec::with_capacity(documents.len());
                for chunk in documents.chunks(32) {
                    let rows = tokenizer
                        .encode(
                            chunk.iter().map(AsRef::as_ref).collect::<Vec<&str>>(),
                            &options,
                        )
                        .wait()
                        .map_err(error)?;
                    for row in rows.iter() {
                        let doc = row.ids();
                        let doc = &doc[..doc.len().min(available)];
                        let mut ids = Vec::with_capacity(fixed + doc.len());
                        let mut types = Vec::with_capacity(ids.capacity());
                        if let Some(bos) = prepend {
                            ids.push(*bos);
                            types.push(0);
                        }
                        let doc_type = template
                            .b_type_id
                            .ok_or_else(|| error("missing document in pair template"))?;
                        for (markers, tokens, ty) in [
                            (&template.prefix, query, template.a_type_id),
                            (&template.infix, doc, doc_type),
                            (&template.suffix, &[][..], 0),
                        ] {
                            ids.extend(markers.iter().map(|&(id, _)| u32::from(id)));
                            types.extend(markers.iter().map(|&(_, ty)| u32::from(ty)));
                            ids.extend_from_slice(tokens);
                            types.resize(ids.len(), u32::from(ty));
                        }
                        result.push((ids, types));
                    }
                }
                Ok(result)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::testing::word_level;
    use tokenizers_legacy::Tokenizer as Legacy;

    fn pair_tokenizer(roberta: bool) -> Legacy {
        let tokenizer = word_level(&["[UNK]", "query", "one", "two", "[CLS]", "[SEP]"], &[]);
        let mut raw = tokenizer.inner().legacy().unwrap().clone();
        let sep = ("[SEP]".to_string(), 5);
        let cls = ("[CLS]".to_string(), 4);
        if roberta {
            raw.with_post_processor(Some(
                tokenizers_legacy::processors::roberta::RobertaProcessing::new(sep, cls),
            ));
        } else {
            raw.with_post_processor(Some(
                tokenizers_legacy::processors::bert::BertProcessing::new(sep, cls),
            ));
        }
        raw
    }

    #[test]
    fn paired_truncation_preserves_query_separators_and_segment_ids() {
        for roberta in [false, true] {
            let json = pair_tokenizer(roberta).to_string(false).unwrap();
            let canonical = tokenizers::canonicalize_str(&json).unwrap();
            let (ids, types) = if roberta {
                (vec![4, 1, 1, 5, 5, 2, 5], vec![0; 7])
            } else {
                (vec![4, 1, 1, 5, 2, 5], vec![0, 0, 0, 0, 1, 1])
            };
            for file in [&json, &canonical] {
                let tk = Tokenizer::from_bytes(file.as_bytes()).unwrap();
                let pair =
                    |cap, total| tk.encode_pair_bounded("query query", "one two", cap, total);
                assert_eq!(pair(1, 512).unwrap(), (ids.clone(), types.clone()));
                assert_eq!(
                    pair(usize::MAX, ids.len()).unwrap(),
                    (ids.clone(), types.clone())
                );
                assert!(pair(2, ids.len() - 1).is_err());
                assert!(pair(0, 512).is_err());
                let (full, _) = pair(2, 512).unwrap();
                assert_eq!(&full[full.len() - 3..], &[2, 3, 5]);
            }
        }
    }

    #[test]
    fn shared_query_batches_match_independent_native_pairs() {
        for roberta in [false, true] {
            let raw = pair_tokenizer(roberta);
            let json = raw.to_string(false).unwrap();
            let docs = ["one", "two one", "one two"].repeat(12);
            let expected = docs
                .iter()
                .map(|&doc| {
                    let pair = raw.encode_fast(("query", doc), true).unwrap();
                    (pair.get_ids().to_vec(), pair.get_type_ids().to_vec())
                })
                .collect::<Vec<_>>();
            for file in [tokenizers::canonicalize_str(&json).unwrap(), json] {
                let tk = Tokenizer::from_bytes(file.as_bytes()).unwrap();
                assert_eq!(
                    tk.encode_pairs_bounded("query", &docs, 4, 16).unwrap(),
                    expected
                );
            }
        }
    }

    #[test]
    fn saved_padding_and_truncation_do_not_override_request_limits() {
        use tokenizers_legacy::{PaddingParams, PaddingStrategy, TruncationParams};
        let mut raw = pair_tokenizer(false);
        raw.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::Fixed(12),
            ..Default::default()
        }));
        raw.with_truncation(Some(TruncationParams {
            max_length: 5,
            ..Default::default()
        }))
        .unwrap();
        let tk = Tokenizer::from_bytes(raw.to_string(false).unwrap().as_bytes()).unwrap();
        let (ids, _) = tk
            .encode_pair_bounded("query query", "one two", 2, 7)
            .unwrap();
        assert_eq!(ids, [4, 1, 1, 5, 2, 3, 5]);
        assert_eq!(tk.encode("query").unwrap(), [1]);
        let text = "query query one two";
        assert_eq!(
            tk.encode_with_special_tokens_bounded(text, 6).unwrap(),
            [4, 1, 1, 2, 3, 5]
        );
        assert_eq!(
            tk.encode_with_special_tokens_bounded(text, 4).unwrap(),
            [4, 1, 1, 5]
        );
        assert_eq!(
            tk.encode_with_offsets(text, true).unwrap().ids,
            [4, 1, 1, 2, 3, 5]
        );
    }
}
