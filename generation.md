# DLCA催化层结构生成demo

## 1. DLCA随机粒子生成并反转体素（生成骨架）

```python
cfg_step1 = make_run_config(
        tag="pipeline_step1",
        box_size=100,      # 体素大小
        n_total=2500,      # 总粒子数
        adhesion_radius=3, # 膨胀半径
        crop=1,
        target_phi=None,
        phi_tol=0.01,
        device="gpu",
        radii=(2, 3, 4, 5, 6, 7), # 粒径
        weights=(0.32, 0.10, 0.10, 0.20, 0.25, 0.03), # 粒径分布
        seed=100,
    )
```

![1764587932291](image/generation/1764587932291.png)

## 2. 向内收缩体素并获取表面

![1764588003079](image/generation/1764588003079.png)
![1764588037074](image/generation/1764588037074.png)

## 3.在表面再进行一次DLCA（模拟粗糙表面）

```python
cfg_step5 = make_run_config(
        tag="pipeline_step5",
        box_size=100,
        n_total=20000,
        adhesion_radius=2.0,
        crop=1,
        target_phi=None,
        phi_tol=0.01,
        device="gpu",
        radii=(1, 2),
        weights=(3, 1),
        seed=123,
    )
```

![1764588182504](image/generation/1764588182504.png)

## 4. 将骨架与粗糙表面求并集，生成催化层体素

![1764588226203](image/generation/1764588226203.png)

## 保存

保存了.npy以及.dat和3dtiff格式，方便查看
