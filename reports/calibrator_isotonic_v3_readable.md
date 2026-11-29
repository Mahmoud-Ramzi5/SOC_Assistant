# Isotonic calibrator v3 — readable export

> Generated from `models/calibrator_isotonic_v3.joblib.NOT_SHIPPED`. This Markdown file is an analysis export; the `.joblib` artifact remains the authoritative serialized model.

## Artifact and provenance

- Artifact: `models/calibrator_isotonic_v3.joblib.NOT_SHIPPED`
- SHA-256: `8bbfdf411af1c71828c08b91ce0bdd705fb8d1978b7537aa12aaa00510219e3c`
- Class: `sklearn.isotonic.IsotonicRegression`
- Generated from warm model: `soc_model_xgb_v7_finetuned_warm.joblib`
- Warm model SHA-256: `baa831a0fc821fcb97ad2151546cb58206d36eee45e40f4f4fc39bf9088aa403`
- Training rows / positives / negatives: `59589` / `9880` / `49709`
- OOF rows: `59589`
- OOF SHA-256: `3729eb9a06e23af18d7d5bf95d7ac08961eec9154fdd3aeea71412252a90e404`
- OOF procedure: classifier-only cross_val_predict on frozen warm preprocessor transform; `5` folds, shuffle=`True`, random_state=`42`, frozen preprocessor=`True`

## Learned estimator attributes

| Attribute | Value |
|---|---|
| `increasing` | `True` |
| `increasing_` | `True` |
| `out_of_bounds` | `clip` |
| `y_min` | `None` |
| `y_max` | `None` |
| `X_min_` | `0.12301910668611526` |
| `X_max_` | `0.38451430201530457` |
| Number of knots | `42` |

## Exact score-to-probability knots

The fitted mapping is piecewise linear between adjacent knots. Inputs below `X_min_` or above `X_max_` are clipped because `out_of_bounds="clip"`. Equal or near-equal output values create flat regions.

| Knot | Raw warm score (`X_thresholds_`) | Calibrated probability (`y_thresholds_`) |
|---:|---:|---:|
| 0 | 0.12301910668611526 | 0.00035711732925847173 |
| 1 | 0.12303029745817184 | 0.00035711732925847173 |
| 2 | 0.12306104600429535 | 0.00041791459079831839 |
| 3 | 0.12307082861661911 | 0.00041791459079831839 |
| 4 | 0.12307238578796387 | 0.0011360767530277371 |
| 5 | 0.12313351780176163 | 0.0011360767530277371 |
| 6 | 0.1231364831328392 | 0.0020030045416206121 |
| 7 | 0.12358570098876953 | 0.0020030045416206121 |
| 8 | 0.12368597090244293 | 0.0021097045391798019 |
| 9 | 0.12377599626779556 | 0.0021097045391798019 |
| 10 | 0.12430325150489807 | 0.011111111380159855 |
| 11 | 0.12688848376274109 | 0.011111111380159855 |
| 12 | 0.12689059972763062 | 0.014310747385025024 |
| 13 | 0.13441437482833862 | 0.014310747385025024 |
| 14 | 0.13576701283454895 | 0.020408164709806442 |
| 15 | 0.13721737265586853 | 0.020408164709806442 |
| 16 | 0.13820287585258484 | 0.071663022041320801 |
| 17 | 0.14891193807125092 | 0.071663022041320801 |
| 18 | 0.15074960887432098 | 0.11291193962097168 |
| 19 | 0.18319703638553619 | 0.11291193962097168 |
| 20 | 0.18482939898967743 | 0.26651480793952942 |
| 21 | 0.18843500316143036 | 0.26651480793952942 |
| 22 | 0.18861481547355652 | 0.28984534740447998 |
| 23 | 0.19195349514484406 | 0.28984534740447998 |
| 24 | 0.19260759651660919 | 0.42715230584144592 |
| 25 | 0.26749894022941589 | 0.42715230584144592 |
| 26 | 0.2711353600025177 | 0.59375 |
| 27 | 0.27725109457969666 | 0.59375 |
| 28 | 0.27823013067245483 | 0.64179104566574097 |
| 29 | 0.30725076794624329 | 0.64179104566574097 |
| 30 | 0.30781340599060059 | 0.84210526943206787 |
| 31 | 0.32832875847816467 | 0.84210526943206787 |
| 32 | 0.32860329747200012 | 0.90860217809677124 |
| 33 | 0.35177040100097656 | 0.90860217809677124 |
| 34 | 0.35349282622337341 | 0.92553192377090454 |
| 35 | 0.36677861213684082 | 0.92553192377090454 |
| 36 | 0.36747515201568604 | 0.95480549335479736 |
| 37 | 0.37268748879432678 | 0.95480549335479736 |
| 38 | 0.37816202640533447 | 0.99186992645263672 |
| 39 | 0.37883570790290833 | 0.99186992645263672 |
| 40 | 0.37959790229797363 | 1 |
| 41 | 0.38451430201530457 | 1 |

## Serialized interpolation object

- `f_` type: `scipy.interpolate._interpolate.interp1d`
- `f_` representation: `<scipy.interpolate._interpolate.interp1d object at 0xffff827b5680>`

## Operational formula

`calibrated_probability = IsotonicRegression(increasing=True, out_of_bounds="clip").predict(raw_warm_probability)`

The calibration input is the warm XGBoost classifier score/probability, not the original feature vector.
