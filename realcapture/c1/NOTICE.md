# Terms of this folder: the Real5-OmniDocBench part of the real-capture check

The files in this folder are derived from OmniDocBench pages and annotations and from Real5-OmniDocBench captures.
They hold query texts (some quote short spans of the pages), relevance labels, page and capture identifiers, pixel
checksums, preparation records and the scores of 12 retrieval systems. No page image and no capture is included.

These files follow OmniDocBench's terms. The OmniDocBench dataset card (opendatalab/OmniDocBench at revision
91fe284bbfacfa687959ae3eb00846ca852aa907) states: "The dataset is for research purposes only and not for commercial use." They are also subject to the terms of the original documents
shown on the pages.

The captures belong to Real5-OmniDocBench (PaddlePaddle/Real5-OmniDocBench at revision b3ca1d3c17c1c9fce8fb99d30e4d401887ee9e8f), whose
card declares the licence `apache-2.0`. The captures show OmniDocBench pages, so OmniDocBench's terms apply to them as
well.

If you use these files, please cite both datasets:

- Changda Zhou and Ziyue Gao and Xueqing Wang and Tingquan Gao and Cheng Cui and Jing Tang and Yi Liu. Real5-OmniDocBench: A Full-Scale Physical Reconstruction Benchmark for Robust Document Parsing in the Wild. arXiv:2603.04205, 2026.
- Linke Ouyang and Yuan Qu and Hongbin Zhou and Jiawei Zhu and Rui Zhang and Qunshu Lin and Bin Wang and Zhiyuan Zhao and Man Jiang and Xiaomeng Zhao and Jin Shi and Fan Wu and Pei Chu and Minghao Liu and Zhenxiang Li and Chao Xu and Bo Zhang and Botian Shi and Zhongying Tu and Conghui He. OmniDocBench: Benchmarking Diverse PDF Document Parsing with Comprehensive Annotations. 2024.

Some query texts are published with personal details removed. The runner rebuilds them on your machine from the
pinned OmniDocBench annotation file.
