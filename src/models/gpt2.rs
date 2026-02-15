use anyhow::{Error, Result, anyhow};
use ndarray::{Array1, Array2, Array4, ArrayView3};
use ort::ep::WebGPUExecutionProvider;
use ort::inputs;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{Tensor, TensorRef};

use tokenizers::Tokenizer;

use crate::sampling::sample_topk;

const EOS_TOKEN_ID: usize = 50256; // 

pub struct GPT2 {
    model: Session,
    tokenizer: Tokenizer,
}

impl GPT2 {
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
            .encode(GPT2::chat_template(prompt), false)
            .map_err(|err| anyhow!("{err}"))?;

        let token_ids: Vec<i64> = tokens.get_ids().iter().map(|&i| i as i64).collect();
        let batch_size = 1;
        let sequence_length = token_ids.len();
        
        let mut input_ids = Array2::from_shape_vec((batch_size, sequence_length), token_ids)?;
        let mut attention_mask = Array2::<i64>::ones((batch_size, sequence_length));
        let mut past_key_values: Vec<Array4<f32>> = vec![Array4::zeros((batch_size, 16, 0, 64)); 48];
        let use_cache_branch = Array1::from_shape_vec((1,), vec![true])?;
        
        let max_step = 90;
        let mut generated_tokens = Vec::with_capacity(max_step);
        
        for step in 0..max_step {
            let mut inputs = inputs![
                "input_ids" => TensorRef::from_array_view(&input_ids)?,
                "attention_mask" => TensorRef::from_array_view(&attention_mask)?,
                "use_cache_branch" => TensorRef::from_array_view(&use_cache_branch)?
            ];

            for layer in 0..24 {
                inputs.push((
                    format!("past_key_values.{layer}.key").into(),
                    TensorRef::from_array_view(&past_key_values[layer * 2])?.into(),
                ));
                inputs.push((
                    format!("past_key_values.{layer}.value").into(),
                    TensorRef::from_array_view(&past_key_values[layer * 2 + 1])?.into(),
                ));
            }

            let output = self.model.run(inputs)?;
            let logits = output["logits"]
                .try_extract_array::<f32>()?
                .into_dimensionality::<ndarray::Ix3>()?
                .to_owned();
            
            for layer in 0..24 {
                past_key_values[layer * 2] = output[format!("present.{layer}.key")]
                    .try_extract_array::<f32>()?
                    .into_dimensionality::<ndarray::Ix4>()?
                    .to_owned();
                    
                past_key_values[layer * 2 + 1] = output[format!("present.{layer}.value")]
                    .try_extract_array::<f32>()?
                    .into_dimensionality::<ndarray::Ix4>()?
                    .to_owned();
            }
            
            drop(output);
            
            let sss = logits.shape()[1];
            
            let last_logit = logits.slice(ndarray::s![0, sss - 1, ..]);
            let next_token_id = sample_topk(last_logit, 0.7);
            
            if next_token_id == EOS_TOKEN_ID as u32 {
                break
            }
            
            generated_tokens.push(next_token_id);
            
            let past_sequence_length = past_key_values[0].shape()[2];
            
            input_ids = Array2::from_shape_vec((batch_size, 1), vec![next_token_id as i64])?;
            attention_mask = Array2::ones((batch_size, past_sequence_length + 1))
        }

        let text = self.tokenizer.decode(&generated_tokens, true).map_err(|e| anyhow!("{e}"))?;
        
        Ok(text)
    }

    fn chat_template(prompt: &str) -> String {
        format!("{prompt}")
    }
}

