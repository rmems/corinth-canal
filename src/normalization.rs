// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Voltage normalization options used by the SAAQ routing path.

/// Parameters for one-dimensional Carandini-Heeger divisive normalization.
///
/// The routing embedding is treated as an ordered population. Each component
/// pools squared, rectified activity from a finite Gaussian neighborhood.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DivisiveNormalizationConfig {
    /// Semi-saturation constant (the equation adds `sigma²`).
    pub sigma: f32,
    /// Divisive exponent; 1.0 is the canonical form.
    pub alpha: f32,
    /// Gaussian kernel standard deviation in embedding dimensions.
    pub bandwidth: f32,
    /// Neighborhood radius in embedding dimensions.
    pub radius: usize,
}

impl Default for DivisiveNormalizationConfig {
    fn default() -> Self {
        Self {
            sigma: 0.1,
            alpha: 1.0,
            bandwidth: 2.0,
            radius: 6,
        }
    }
}

impl DivisiveNormalizationConfig {
    fn valid(self) -> bool {
        self.sigma.is_finite()
            && self.sigma > 0.0
            && self.alpha.is_finite()
            && self.alpha > 0.0
            && self.bandwidth.is_finite()
            && self.bandwidth > 0.0
    }
}

/// Apply half-wave rectification followed by local Gaussian divisive
/// normalization. Invalid parameters leave the input unchanged.
pub fn divisive_normalize(values: &mut [f32], config: DivisiveNormalizationConfig) {
    if values.is_empty() || !config.valid() {
        return;
    }
    let rectified: Vec<f32> = values
        .iter()
        .map(|v| if v.is_finite() { v.max(0.0) } else { 0.0 })
        .collect();
    let sigma2 = config.sigma * config.sigma;
    let mut out = Vec::with_capacity(values.len());
    for (i, &value) in rectified.iter().enumerate() {
        let start = i.saturating_sub(config.radius);
        let end = i
            .saturating_add(config.radius)
            .saturating_add(1)
            .min(values.len());
        let mut pooled = 0.0f32;
        let mut weight_sum = 0.0f32;
        for (j, &neighbor) in rectified.iter().enumerate().take(end).skip(start) {
            let distance = i.abs_diff(j) as f32;
            let weight = (-0.5 * (distance / config.bandwidth).powi(2)).exp();
            pooled += weight * neighbor * neighbor;
            weight_sum += weight;
        }
        let denominator = sigma2 + pooled / weight_sum.max(f32::MIN_POSITIVE);
        out.push(value / denominator.powf(config.alpha));
    }
    values.copy_from_slice(&out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectifies_and_scales_each_component_by_its_local_pool() {
        let config = DivisiveNormalizationConfig {
            sigma: 1.0,
            alpha: 1.0,
            bandwidth: 0.1,
            radius: 0,
        };
        let mut values = [2.0, -3.0, 1.0];
        divisive_normalize(&mut values, config);
        assert!((values[0] - 0.4).abs() < 1e-6);
        assert_eq!(values[1], 0.0);
        assert!((values[2] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn invalid_config_preserves_values() {
        let mut values = [1.0, -2.0];
        divisive_normalize(
            &mut values,
            DivisiveNormalizationConfig {
                sigma: 0.0,
                ..Default::default()
            },
        );
        assert_eq!(values, [1.0, -2.0]);
    }

    #[test]
    fn nearby_activity_suppresses_a_component_more_than_distant_activity() {
        let config = DivisiveNormalizationConfig {
            sigma: 1.0,
            alpha: 1.0,
            bandwidth: 1.0,
            radius: 1,
        };
        let mut near = [1.0, 10.0, 0.0];
        let mut far = [1.0, 0.0, 10.0];
        divisive_normalize(&mut near, config);
        divisive_normalize(&mut far, config);
        assert!(near[0] < far[0]);
    }
}
