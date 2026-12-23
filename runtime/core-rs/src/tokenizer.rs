//! Native Rust tokenizer wrapper over `tokenizers` (`tokenizer.json`), zero Python dependencies.

use std::path::Path;

use tokenizers::{PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};

use crate::CoreError;

/// Flattened batch tensors ready for zero-copy ONNX Runtime tensor construction.
#[derive(Debug, Clone)]
pub struct TokenizedBatch {
    pub batch_size: usize,
    pub seq_len: usize,
    pub input_ids: Vec<i64>,
    pub attention_mask: Vec<i64>,
}

/// Fast UTF-8 native tokenizer matching `lite-lab`'s `tokenizer.json` configuration bit-for-bit.
pub struct NativeTokenizer {
    inner: Tokenizer,
    max_seq_length: usize,
    pad_id: u32,
}

impl NativeTokenizer {
    /// Load `tokenizer.json` with exact truncation and padding settings.
    pub fn from_file(
        path: impl AsRef<Path>,
        max_seq_length: usize,
        pad_token: &str,
    ) -> Result<Self, CoreError> {
        let mut inner = Tokenizer::from_file(path.as_ref())
            .map_err(|err| CoreError::Tokenizer(err.to_string()))?;

        let pad_id = inner.token_to_id(pad_token).unwrap_or(0);

        inner
            .with_truncation(Some(TruncationParams {
                max_length: max_seq_length,
                ..Default::default()
            }))
            .map_err(|err| CoreError::Tokenizer(err.to_string()))?;

        inner.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            pad_id,
            pad_token: pad_token.to_owned(),
            ..Default::default()
        }));

        Ok(Self {
            inner,
            max_seq_length,
            pad_id,
        })
    }

    /// Configured maximum sequence length.
    pub fn max_seq_length(&self) -> usize {
        self.max_seq_length
    }

    /// Configured padding token ID.
    pub fn pad_id(&self) -> u32 {
        self.pad_id
    }

    /// Tokenize a batch of strings (with optional prompt prefix) into flat `[B, L]` `i64` buffers.
    pub fn encode_batch(
        &self,
        texts: &[&str],
        prompt_prefix: Option<&str>,
    ) -> Result<TokenizedBatch, CoreError> {
        if texts.is_empty() {
            return Ok(TokenizedBatch {
                batch_size: 0,
                seq_len: 0,
                input_ids: Vec::new(),
                attention_mask: Vec::new(),
            });
        }

        let owned_inputs: Vec<String>;
        let slice_inputs: Vec<&str> = if let Some(prefix) = prompt_prefix {
            if prefix.is_empty() {
                texts.to_vec()
            } else {
                owned_inputs = texts.iter().map(|t| format!("{prefix}{t}")).collect();
                owned_inputs.iter().map(String::as_str).collect()
            }
        } else {
            texts.to_vec()
        };

        let encodings = self
            .inner
            .encode_batch(slice_inputs, true)
            .map_err(|err| CoreError::Tokenizer(err.to_string()))?;

        let batch_size = encodings.len();
        let seq_len = encodings
            .iter()
            .map(|enc| enc.get_ids().len())
            .max()
            .unwrap_or(0);

        let total = batch_size.saturating_mul(seq_len);
        let mut input_ids = Vec::with_capacity(total);
        let mut attention_mask = Vec::with_capacity(total);

        for enc in &encodings {
            let ids = enc.get_ids();
            let mask = enc.get_attention_mask();
            for &id in ids {
                input_ids.push(i64::from(id));
            }
            for &m in mask {
                attention_mask.push(i64::from(m));
            }
            // Safety pad if any encoding ever falls short of max seq_len
            let deficit = seq_len.saturating_sub(ids.len());
            for _ in 0..deficit {
                input_ids.push(i64::from(self.pad_id));
                attention_mask.push(0);
            }
        }

        Ok(TokenizedBatch {
            batch_size,
            seq_len,
            input_ids,
            attention_mask,
        })
    }
}
