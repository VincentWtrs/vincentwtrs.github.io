---
layout: post
title: An Example Post
subtitle: Trying out the notebook workflow
tags: [demo]
comments: false
author: Vincent Wauters
mathjax: true
date: 2026-12-09
---

This is an example post to try out the workflow. Every code cell below says which tag it has; change the tags, re-run the script and look at what ends up in the draft.

We draw a sample from a normal distribution and look at its mean $\bar{x}$:

$$\bar{x} = \frac{1}{n} \sum_{i=1}^{n} x_i$$


```python
# No tag: code and output are both shown.
sample = rng.normal(loc=5, scale=2, size=1_000)
print(f"Sample mean: {sample.mean():.3f}")
```

    Sample mean: 4.904


<details markdown="1">
<summary>Show code</summary>

```python
# Tag: collapse_input. The figure is shown, this code is folded behind a 'Show code' toggle.
fig, ax = plt.subplots(figsize=(6, 3))
ax.hist(sample, bins=40, color="#257de0")
ax.axvline(sample.mean(), color="#191919", linewidth=2)
ax.set(xlabel="$x$", ylabel="count")
ax.spines[["top", "right"]].set_visible(False)
plt.show()
```

</details>


    
![png](/assets/img/example_post/output_3_0.png)
    





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
    .dataframe tbody tr th {
        vertical-align: top;
    }
    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>count</th>
      <th>mean</th>
      <th>std</th>
      <th>min</th>
      <th>25%</th>
      <th>50%</th>
      <th>75%</th>
      <th>max</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>x</th>
      <td>1000.0</td>
      <td>4.9</td>
      <td>1.95</td>
      <td>-2.8</td>
      <td>3.62</td>
      <td>4.85</td>
      <td>6.23</td>
      <td>11.13</td>
    </tr>
  </tbody>
</table>
</div>




```python
# Tag: remove_output. This code is shown, its noisy output is not.
for i in range(20):
    print(f"debug line {i}")
```

That's all there is to it.
