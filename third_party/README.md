# Third-party dependencies

Initialize after clone:

```bash
git submodule update --init --recursive
pip install -e third_party/Pi3
```

| Submodule | Purpose |
|-----------|---------|
| `Pi3` | [Pi3 / Pi3X](https://github.com/yyfz/Pi3) scene lifting |
| `hot3d` | [HOT3D toolkit](https://github.com/facebookresearch/hot3d) poses and object meshes |

If submodule clone fails, clone manually into these paths and `pip install -e third_party/Pi3`.