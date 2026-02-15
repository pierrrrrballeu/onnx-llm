pub mod sampling;
mod models;

#[cfg(test)]
mod tests;

use anyhow::{Error, Result};
use models::{GPT2, Qwen};

fn main() -> Result<(), Error> {
    let text = Qwen::create(
        r#"Qwen2.5-0.5B-Instruct\onnx\model.onnx"#,
        r#"Qwen2.5-0.5B-Instruct\onnx\tokenizer.json"#,
    )?
    .generate("こんにちは！")?;
    
    // let text = Qwen::create(
    //     r#"gpt2\decoder_model_merged.onnx"#,
    //     r#"gpt2\tokenizer.json"#,
    // )?
    // .generate("i am elon musk.")?;
    
    println!("{text}");

    Ok(())
}
