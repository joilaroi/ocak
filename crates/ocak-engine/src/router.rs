//! Renormalised softmax only. Other routing semantics belong to their adapters.
pub(crate) fn top_softmax(logits: &[f32], k: usize, rank_logits: bool) -> Result<Vec<(usize, f32)>, &'static str> {
    if k == 0 || k > logits.len() || logits.iter().any(|x| !x.is_finite()) {
        return Err("invalid router fanout or non-finite logits");
    }
    let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut ids: Vec<_> = (0..logits.len()).collect();
    // Preserve the original two normalisations and rank order outside the profile.
    let mut probs = Vec::new();
    if !rank_logits {
        probs = logits.iter().map(|x| (x - peak).exp()).collect::<Vec<_>>();
        let sum: f32 = probs.iter().sum();
        for p in &mut probs {
            *p /= sum;
        }
    }
    let scores = if rank_logits { logits } else { probs.as_slice() };
    ids.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    ids.truncate(k);
    let mut route: Vec<_> = ids.into_iter().map(|i| {
        let p = if rank_logits { (logits[i] - peak).exp() } else { probs[i] };
        (i, p)
    }).collect();
    let sum: f32 = route.iter().map(|&(_, w)| w).sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err("invalid selected router mass");
    }
    for (_, weight) in &mut route {
        *weight /= sum;
    }
    Ok(route)
}

#[test]
fn route_contract() {
    // Both losing exponentials round to zero in FP32, but the higher logit wins.
    let x = [0., -200., -150.];
    assert_eq!(top_softmax(&x, 2, true).unwrap(), [(0, 1.), (2, 0.)]);
    assert_eq!(top_softmax(&x, 2, false).unwrap(), [(0, 1.), (1, 0.)]);
    assert_eq!(top_softmax(&[-0., 0., -1.], 2, true).unwrap(), [(0, 0.5), (1, 0.5)]);
    for k in [0, 4] {
        assert!(top_softmax(&x, k, true).is_err());
    }
    for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(top_softmax(&[0., v], 1, true).is_err());
    }
    for k in 1..=4 {
        let r = top_softmax(&[1., 3., 3., 2.], k, true).unwrap();
        assert_eq!(r.iter().map(|p| p.0).collect::<Vec<_>>(), &[1, 2, 3, 0][..k]);
        assert!((r.iter().map(|p| p.1).sum::<f32>() - 1.).abs() < 1e-6);
    }
}

pub(crate) fn conventional(x: &[f32], k: usize) -> Result<Vec<(usize,f32)>, &'static str> {
    top_softmax(x, k, cfg!(feature = "polaris-fp32"))
}

#[test]
fn pe_router_order() {
    let ids = conventional(&[0., -200., -150.], 2).unwrap();
    assert_eq!(ids[1].0, if cfg!(feature="polaris-fp32") { 2 } else { 1 });
    assert!(conventional(&[1.,2.,f32::NAN], 1).is_err());
}
