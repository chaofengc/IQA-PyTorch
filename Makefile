refresh: clean build install build_dist release 

build:
	python -m build

install:
	pip install .

build_dist:
	make clean
	python -m build

release:
	python -m twine upload dist/*

# test calibration and forward inference
test: test_forward test_cal
test_all:
	python -m pytest tests -v

.PHONY: lint test_fast test_integration test_all test_cal

lint:
	ruff check .

test_fast:
	HF_HUB_OFFLINE=1 python -m pytest tests -q --strict-markers -m "not (slow or network or gpu or dataset or calibration)"

# Keep the nightly download and memory requirements bounded on CPU runners.
test_integration:
	python -m pytest -q \
		tests/test_face_align_parity.py \
		'tests/test_metric_general.py::test_forward[lpips]' \
		'tests/test_metric_general.py::test_forward[musiq]' \
		'tests/test_metric_general.py::test_forward[niqe]' \
		'tests/test_metric_general.py::test_gradient_backward[lpips]' \
		'tests/test_metric_general.py::test_gradient_backward[ssim]' \
		'tests/test_metric_general.py::test_cpu_gpu_consistency[psnr]' \
		'tests/test_metric_general.py::test_cpu_gpu_consistency[lpips]'

test_cal:
	python -m pytest tests/ -m calibration -v

test_forward:
	pytest tests/test_metric_general.py::test_forward -v  

test_cs:
	pytest tests/test_metric_general.py::test_cpu_gpu_consistency -v

test_grad:
	pytest tests/test_metric_general.py::test_gradient_backward -v

test_dataset:
	pytest tests/test_datasets_general.py::test_datasets_loading -v

test_fr_dataset:
	pytest tests/test_datasets_general.py::test_fr_datasets_loading -v

clean:
	rm -rf __pycache__
	rm -rf pyiqa/__pycache__
	rm -r pyiqa.egg-info
	rm -rf build
	rm -rf dist
	pip uninstall -y pyiqa || true
