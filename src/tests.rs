use ort::session::Session;
use tokenizers::Tokenizer;

#[test]
fn test_tokenizer() {
    let tokenizer = Tokenizer::from_file(format!(
        r#"Qwen2.5-0.5B-Instruct\onnx\tokenizer.json"#
    ))
    .unwrap();
}

#[test]
fn model_info() {
    let session = Session::builder()
        .unwrap()
        .commit_from_file(r#"gpt2\decoder_model_merged.onnx"#)
        .unwrap();
    
    let meta = session.metadata().unwrap();
	if let Some(x) = meta.name() {
		println!("Name: {x}");
	}
	if let Some(x) = meta.description() {
		println!("Description: {x}");
	}
	if let Some(x) = meta.producer() {
		println!("Produced by {x}");
	}
    
	if let Ok(custom_keys) = meta.custom_keys()
		&& !custom_keys.is_empty()
	{
		println!("=== Custom keys ===");
		for key in custom_keys {
			if let Some(value) = meta.custom(&key) {
				println!("    {key}: {value}");
			}
		}
	};
    
	println!("=== Inputs ===");
	for (i, input) in session.inputs().iter().enumerate() {
		println!("    {i} {}: {}", input.name(), input.dtype());
	}
	println!("=== Outputs ===");
	for (i, output) in session.outputs().iter().enumerate() {
		println!("    {i} {}: {}", output.name(), output.dtype());
	}
}
