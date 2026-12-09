PYTHONPATH := src

.PHONY: test demo bench fault-replay shadow-demo shadow-bench serve

test:
	PYTHONPATH=$(PYTHONPATH) python3 -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH) python3 -m extrude_die_align.cli demo

bench:
	PYTHONPATH=$(PYTHONPATH) python3 -m extrude_die_align.cli bench --items 1500 --batch-size 50

fault-replay:
	PYTHONPATH=$(PYTHONPATH) python3 -m extrude_die_align.cli fault-replay

shadow-demo:
	PYTHONPATH=$(PYTHONPATH) python3 -m extrude_die_align.cli shadow-demo

shadow-bench:
	PYTHONPATH=$(PYTHONPATH) python3 -m extrude_die_align.cli shadow-bench --items 1000 --repetitions 3

serve:
	PYTHONPATH=$(PYTHONPATH) python3 -m extrude_die_align.cli serve --host 0.0.0.0 --port 8000
