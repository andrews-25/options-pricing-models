# Black-Scholes PINN Improvement Plan

## Overview
Address performance and accuracy improvements for the Black-Scholes PINN implementation.

---

## 1. Error Diagnostic (Quick Win)
Add error heatmap function to visualize where MAE is concentrated.

**File:** `Black-Scholes.py`
- Add `evaluate_error_map()` function to generate contour plot of absolute errors
- Validate hypothesis that errors spike near S≈K at small t

---

## 2. Importance Sampling (High Impact)
Modify `collocation_points` to oversample near the money.

**Changes:**
- 60% of interior points sampled from N(K, 0.15K)
- 40% uniform across full domain
- Expected: significant MAE reduction

---

## 3. Smooth Terminal Payoff (High Impact)
Replace non-differentiable kink with smooth approximation.

**Changes:**
- Replace `tf.maximum(S_term - K, 0)` with `epsilon * tf.math.softplus((S_term - K) / epsilon)`
- epsilon = 0.5 (tunable)

---

## 4. Dynamic Loss Weighting (Medium Impact)
Add curriculum schedule for loss weights.

**Changes:**
- Terminal weight: starts at 0.7, anneals to 0.3
- PDE weight: starts at 0.3, anneals to 0.7
- Boundary weights: scale proportionally

---

## 5. Better LR Schedule (Medium Impact)
Replace abrupt LR reduction with smooth decay.

**Changes:**
- Use `tf.keras.optimizers.schedules.CosineDecay` or `ReduceLROnPlateau`
- Or: implement gradual decay instead of 0.65 multiplier every 500 epochs

---

## 6. Move Tensor Conversion (Minor Optimization)
Fix retracing issue in training loop.

**Changes:**
- Convert tensors in `train()` before passing to `@tf.function`
- Or: handle conversion inside function without retracing

---

## 7. Validation Tracking (Diagnostic)
Add held-out validation set.

**Changes:**
- Create fixed validation grid
- Track validation loss alongside training loss every 100 epochs

---

## Testing Approach

1. Run baseline → record MAE
2. Apply each improvement incrementally
3. Measure MAE after each change to isolate impact
4. Final validation: compare error heatmaps before/after

## Expected Results

| Target | MAE |
|--------|-----|
| Current | ~0.05 |
| After importance sampling + smooth payoff | ~0.02 |
| After all improvements | <0.01 |
