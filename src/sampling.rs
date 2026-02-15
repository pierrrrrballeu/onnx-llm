// candle-transformers/src/generation/mod.rs

use ndarray::ArrayView1;

const TOPK: usize = 50;

pub fn sample_topk<T>(logits: ArrayView1<T>, temperature: f32) -> u32 
where T: Into<f32> + Copy,
{
    let mut indexed_logits: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(idx, &logit)| (idx, logit.into()))
        .collect();

    indexed_logits.sort_by(|a, b| b.1.total_cmp(&a.1));
    indexed_logits.truncate(TOPK);

    let max_logit = indexed_logits[0].1;
    let mut probabilities: Vec<(usize, f32)> = indexed_logits
        .into_iter()
        .map(|(idx, logit)| {
            let scaled = (logit - max_logit) / temperature;
            (idx, scaled.exp())
        })
        .collect();

    let sum_exp: f32 = probabilities.iter().map(|(_, prob)| prob).sum();
    for (_, prob) in probabilities.iter_mut() {
        *prob /= sum_exp;
    }

    let r: f32 = rand::random();

    let mut cumulative_prob = 0.0;
    for (idx, prob) in probabilities {
        cumulative_prob += prob;
        if r <= cumulative_prob {
            return idx as u32;
        }
    }

    0
}