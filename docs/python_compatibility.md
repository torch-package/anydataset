# Python 兼容性

`anydataset` 的运行下限是 Python 3.12。源码只使用 3.12 及更新版本可用的语法和
标准库特性。

## 约定

- 可以自由使用 PEP 695 语法（`type Alias = ...`、`def f[T](...)`、`class C[T]`）、
  `match` / `case` 和 3.12 之前加入的标准库特性（`StrEnum`、`Self`、
  `NotRequired`、严格长度 `zip(strict=True)`）。
- 不再维护跨旧版本的兼容垫片（`anydataset._compat` 已删除）；需要
  `StrEnum`、`Self`、`NotRequired` 时直接从 `enum` / `typing` 引入，
  严格长度 `zip` 直接使用 `zip(..., strict=True)`。

## 验证

最低版本验证必须用同一个明确的 Python 3.12 interpreter 完成编译和测试，避免
`python3` 与 `python` 指向不同环境。`PYTHON` 按本机环境替换：

```bash
PYTHON=/path/to/python3.12
PYTHONPYCACHEPREFIX=/tmp/anydataset-pycache "$PYTHON" -m compileall -q src tests examples
"$PYTHON" -m ruff check src tests scripts examples
"$PYTHON" -m basedpyright --pythonpath "$PYTHON"
"$PYTHON" scripts/check_type_completeness.py
PYTHONPYCACHEPREFIX=/tmp/anydataset-pycache PYTHONPATH=src "$PYTHON" -m pytest -q
```

`pyproject.toml` 的 `requires-python >= 3.12` 是安装下限；classifiers 当前列出
Python 3.12。发布前至少验证 3.12，并在声称某个版本已验证时使用对应 interpreter
重复以上完整门禁。
