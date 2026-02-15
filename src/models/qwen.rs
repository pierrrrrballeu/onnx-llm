use anyhow::{Error, Result, anyhow};
use half::f16;
use ndarray::{Array2, Array4, ArrayView1, ArrayView3};
use ort::ep::WebGPUExecutionProvider;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use tokenizers::Tokenizer;
use crate::sampling::sample_topk;

const EOS_TOKEN_ID: u32 = 151643; // <|endoftext|>
const IM_END_TOKEN_ID: u32 = 151645; // <|im_end|>

pub struct Qwen {
    model: Session,
    tokenizer: Tokenizer,
}

impl Qwen {
    pub fn create(model_path: &'static str, tokenizer_path: &'static str) -> Result<Self, Error> {
        let model = Session::builder()?
            .with_execution_providers(&[WebGPUExecutionProvider::default().build()])?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .commit_from_file(model_path)?;

        let tokenizer = Tokenizer::from_file(tokenizer_path).unwrap();

        Ok(Self { tokenizer, model })
    }

    pub fn generate(&mut self, prompt: &str) -> Result<String, Error> {
        let tokens = self
            .tokenizer
            .encode(Qwen::chat_template(prompt), false)
            .map_err(|err| anyhow!("tokenizer err: {err}"))?;
        let token_ids: Vec<i64> = tokens.get_ids().iter().map(|&i| i as i64).collect();

        let batch_size = 1;
        let sequence_length = token_ids.len();

        let mut input_ids: Array2<i64> =
            Array2::from_shape_vec((batch_size, sequence_length), token_ids)?;
        let mut attention_mask: Array2<i64> = Array2::ones((batch_size, 0 + sequence_length));
        let mut position_ids: Array2<i64> =
            Array2::from_shape_fn((1, sequence_length), |(_, i)| i as i64);

        let mut past_key_value: Vec<Array4<f16>> = 
            vec![Array4::default((batch_size, 2, 0, 64)); 48];

        let mut generated_tokens: Vec<u32> = vec![];

        for step in 0..90 {
            let mut inputs = ort::inputs![
                "input_ids" => TensorRef::from_array_view(&input_ids)?,
                "attention_mask" => TensorRef::from_array_view(&attention_mask)?,
                "position_ids" => TensorRef::from_array_view(&position_ids)?
            ];

            for layer in 0..24 {
                inputs.push((
                    format!("past_key_values.{layer}.key").into(),
                    TensorRef::from_array_view(&past_key_value[layer * 2])?.into(),
                ));
                inputs.push((
                    format!("past_key_values.{layer}.value").into(),
                    TensorRef::from_array_view(&past_key_value[layer * 2 + 1])?.into(),
                ));
            }

            let output = self.model.run(inputs)?;

            let logits = output["logits"]
                .try_extract_array::<f16>()?
                .into_dimensionality::<ndarray::Ix3>()?
                .to_owned();

            for layer in 0..24 {
                past_key_value[layer * 2] = output[format!("present.{layer}.key")]
                    .try_extract_array::<f16>()?
                    .into_dimensionality::<ndarray::Ix4>()?
                    .to_owned();
                    
                past_key_value[layer * 2 + 1] = output[format!("present.{layer}.value")]
                    .try_extract_array::<f16>()?
                    .into_dimensionality::<ndarray::Ix4>()?
                    .to_owned();
            }
            
            drop(output);
            let seq_len = logits.shape()[1];
            let last_logit = logits.slice(ndarray::s![0, seq_len - 1, ..]);
            let next_token_id = sample_topk(last_logit, 0.7);
            if next_token_id == EOS_TOKEN_ID || next_token_id == IM_END_TOKEN_ID {
                break
            }
            
            generated_tokens.push(next_token_id);
            
            let past_sequence_length = past_key_value[0].shape()[2];
            
            input_ids = Array2::from_shape_vec((batch_size, 1), vec![ next_token_id as i64])?;
            attention_mask = Array2::ones((batch_size, past_sequence_length + 1));
            position_ids = Array2::from_shape_fn((batch_size, 1), |(_, _)| past_sequence_length as i64);
        }

        let text = self.tokenizer.decode(&generated_tokens, true).map_err(|err| anyhow!("{err}"))?;
        
        Ok(text)
    }

    fn chat_template(prompt: &str) -> String {
        format!(
            r#"<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"#,
            prompt
        )
    }
}
