"""Собирает автономный скрипт Kaggle из проверенных этапов проекта."""

import json
from pathlib import Path
from shutil import copyfile
from textwrap import indent

HERE = Path(__file__).resolve().parent
STAGES = {
    "download": ("bts/download_bts.py", "main"),
    "profile": ("quality/profile_bts.py", "profile"),
    "clean": ("cleaning/clean_bts.py", "clean"),
    "store": ("storage/store_bts.py", "store"),
}


def build(destination):
    destination.mkdir(parents=True, exist_ok=True)
    parts = [(HERE / "pipeline.py").read_text(encoding="utf-8")]
    reference = HERE.parents[1] / "docs/bts-manifest.json"
    parts.append(f"REFERENCE = {json.loads(reference.read_text(encoding='utf-8'))!r}")
    for name, (path, entry) in STAGES.items():
        source = (HERE.parent / path).read_text(encoding="utf-8")
        source, guard, _ = source.partition('if __name__ == "__main__":')
        if not guard:
            raise ValueError(f"Не найдена точка входа в {path}")
        # Отдельная область видимости сохраняет константы каждого этапа.
        parts.append(f"def make_{name}():\n{indent(source, '    ')}\n    return {entry}")
    calls = ", ".join(f"make_{name}()" for name in STAGES)
    parts.append(f'if __name__ == "__main__":\n    main({calls})\n')
    script = destination / "run_pipeline.py"
    code = "\n\n".join(parts)
    compile(code, str(script), "exec")
    script.write_text(code, encoding="utf-8")
    copyfile(HERE / "kernel-metadata.json", destination / "kernel-metadata.json")
    return script


if __name__ == "__main__":
    print(build(HERE.parents[1] / "runs/pipeline-kernel"))
