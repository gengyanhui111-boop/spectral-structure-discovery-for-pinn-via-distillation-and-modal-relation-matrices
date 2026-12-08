本目录产出四张独立图（fig5_C1..C4），分别插入论文 Results 的 4.1 节，对应论文 Figure 2–5。

**通用版式**：每个算例一行四栏——Ground truth / Plain student / Structured student / Absolute error（constrained）。2D 算例（C2、C4）为真实空间云图，色标在真值与预测间共享；1D 时空算例（C1、C3）第一栏为 x–t 演化场，后三栏为该时刻的一维剖面与误差，误差栏用独立色标。

数据来源：seed=0 模型按冻结协议重跑，held-out MSE 与冻结 JSON 逐位吻合到 6 位小数。真值面板不再叠加训练采样点。

---

**Figure 2. C1 Burgers: reference space-time field and student profiles.** Ground truth is the space-time solution $u(x,t)$ over $t\in[0,0.5]$; the solution at the terminal time $t=0.5$ is the regression snapshot, marked by the dashed line. The next two panels compare the plain and structure-constrained width-20 students against the truth at that time; the last panel is the absolute error of the constrained student. Both profiles track the truth closely, and the residual is concentrated at the periodic domain ends.

**Figure 3. C2 Poisson disk: reference field and student predictions.** Ground truth (left), followed by the plain and structure-constrained students and the absolute error of the constrained student. The plain student collapses to an almost uniform field and loses the three-lobed angular structure; the constrained student recovers it, and its error map is concentrated in narrow bands near the disk boundary.

**Figure 4. C3 standing wave: reference field and student profiles.** Ground truth is the space-time field; the dashed line marks the sampled slice $t=0.3$. The following panels compare the plain and constrained profiles with the truth and show the constrained absolute error. The constrained profile overlaps the truth almost exactly, whereas the plain student deviates near the extrema.

**Figure 5. C4 Darcy: discrete SEM pressure and student predictions.** Ground truth is the spectral-element pressure field at $t=0.4$, followed by the plain and structure-constrained students and the constrained absolute error. Both students capture the large-scale pattern; the constrained student halves the peak error and reproduces the four-lobe interior structure more faithfully.
