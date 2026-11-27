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


YANDEX_HTML = """<html><body><h1>A. Сумма</h1>
<table><tr><td>Ограничение времени</td><td>1 секунда</td></tr></table>
<p>Даны два числа. Выведите их сумму.</p>
<h2>Пример 1</h2>
<table class="sample-tests"><thead><tr><th>Ввод</th><th>Вывод</th></tr></thead>
<tbody><tr><td><pre>2 3
</pre></td><td><pre>5
</pre></td></tr></tbody></table>
<h2>Пример 2</h2>
<table class="sample-tests"><thead><tr><th>Ввод</th><th>Вывод</th></tr></thead>
<tbody><tr><td><pre>10 -4</pre></td><td><pre>6</pre></td></tr></tbody></table>
</body></html>"""


def test_html_sample_table_with_input_output_columns():
    # Yandex Contest style: one header row "Ввод | Вывод", the cells hold <pre> blocks.
    from hacker.analysis import parse_samples

    text = html_to_text(YANDEX_HTML)
    assert parse_samples(text) == [("2 3\n", "5\n"), ("10 -4\n", "6\n")]
    assert parse_time_limit(text) == 1.0


def test_untitled_example_blocks_and_standard_io_headers():
    from hacker.analysis import parse_samples

    plain = "<p>Print a+b.</p><h3>Example 1</h3><pre>2 3</pre><pre>5</pre>"
    plain += "<h3>Example 2</h3><pre>1 1</pre><pre>2</pre>"
    assert parse_samples(html_to_text(plain)) == [("2 3\n", "5\n"), ("1 1\n", "2\n")]
    std = '<div class="title">Стандартный ввод</div><pre>2 3</pre>'
    std += '<div class="title">Стандартный вывод</div><pre>5</pre>'
    assert parse_samples(html_to_text(std)) == [("2 3\n", "5\n")]
    md = "Legend.\n\n### Пример 1\n\n```\n7 8\n```\n\n```\n15\n```\n"
    assert parse_samples(md) == [("7 8\n", "15\n")]


def test_more_time_limit_wordings():
    assert parse_time_limit("Лимит времени: 2 с") == 2.0
    assert parse_time_limit("TL: 500 ms") == 0.5
    assert parse_time_limit("Ограничение по времени — 1500 миллисекунд") == 1.5


def test_import_separates_author_reference_solution(tmp_path):
    src = tmp_path / "2"
    src.mkdir()
    (src / "statement.md").write_text("GCD.\n\nInput\n\n1 2\n\nOutput\n\n1\n", encoding="utf-8")
    (src / "2-correct.cpp").write_text("// author\nint main(){}\n", encoding="utf-8")
    (src / "2-1.cpp").write_text("// wrong1\nint main(){}\n", encoding="utf-8")
    (src / "2-2.py").write_text("print(1)\n", encoding="utf-8")

    out_dir = import_path(src, tmp_path / "contest")[0]
    task = load_tasks(out_dir)[0]
    assert task.reference is not None and task.reference.name == "ref.cpp"
    assert [w.name for w in task.wrongs] == ["wrong_2-1.cpp", "wrong_2-2.py"]


def test_import_second_reference_is_not_a_wrong_solution(tmp_path):
    src = tmp_path / "3"
    src.mkdir()
    (src / "statement.md").write_text("Sum.\n", encoding="utf-8")
    (src / "3-correct.cpp").write_text("int main(){}\n", encoding="utf-8")
    (src / "3-correct.py").write_text("print(0)\n", encoding="utf-8")
    (src / "3-1.py").write_text("print(1)\n", encoding="utf-8")

    task = load_tasks(import_path(src, tmp_path / "contest")[0])[0]
    assert task.reference.name == "ref.cpp"
    assert [w.name for w in task.wrongs] == ["wrong_3-1.py"]
