import json

from hacker.analysis import parse_samples
from hacker.importer import html_to_text, import_path, parse_time_limit
from hacker.task import load_tasks

CF_HTML = """<html><body><div class="problem-statement">
<div class="header"><div class="title">A. Сумма</div>
<div class="time-limit"><div class="property-title">ограничение по времени на тест</div>
1 секунда</div></div>
<div><p>Даны числа <i>a</i> и <i>b</i>
(&minus;10<sup>9</sup> &le; a, b &le; 10<sup>9</sup>).</p></div>
<div class="input-specification"><div class="section-title">Входные данные</div>
<p>Два числа.</p></div>
<div class="sample-tests"><div class="section-title">Примеры</div>
<div class="sample-test"><div class="input"><div class="title">Входные данные</div><pre>2 3
</pre></div><div class="output"><div class="title">Выходные данные</div><pre>5
</pre></div></div></div>
</div><script>var x = 1;</script></body></html>"""


def test_html_statement_keeps_samples():
    text = html_to_text(CF_HTML)
    assert "var x" not in text and "−10" in text
    assert parse_samples(text) == [("2 3\n", "5\n")]


def test_parse_time_limit():
    assert parse_time_limit("time limit per test: 2 seconds") == 2.0
    assert parse_time_limit("Ограничение времени: 1,5 секунды") == 1.5
    assert parse_time_limit("ограничение по времени на тест\n1 секунда") == 1.0
    assert parse_time_limit("Time limit: 500 ms") == 0.5
    assert parse_time_limit("no limits here") is None


def test_import_folder_of_problems(tmp_path):
    src = tmp_path / "given"
    a = src / "A"
    a.mkdir(parents=True)
    (a / "problem.html").write_text(CF_HTML, encoding="utf-8")
    (a / "sol1.cpp").write_text("int main(){}\n", encoding="utf-8")
    (a / "Решение 2.py").write_text("print(1)\n", encoding="utf-8")
    b = src / "B"
    b.mkdir()
    (b / "task.json").write_text(
        json.dumps(
            {
                "statement": "Print 1.\n\nInput\n\nnothing\n\nOutput\n\n1\n",
                "time_limit": 3,
                "solutions": [{"name": "x.py", "code": "print(2)\n"}],
            }
        ),
        encoding="utf-8",
    )

    dirs = import_path(src, tmp_path / "contest")
    assert [d.name for d in dirs] == ["A", "B"]
    tasks = {t.name: t for t in load_tasks(tmp_path / "contest")}
    a_task, b_task = tasks["A"], tasks["B"]
    assert len(a_task.wrongs) == 2 and a_task.time_limit == 1.0
    assert set(a_task.meta["source_files"].values()) == {"sol1.cpp", "Решение 2.py"}
    assert b_task.time_limit == 3.0 and b_task.wrongs[0].read_text(encoding="utf-8") == "print(2)\n"
