License：
本项目所有资源以MIT协议开源，具体参见项目LICENSE文件。



structure:

我们尽量保证代码在易读性和拓展性上达到一个平衡，为此，我们将每个单独的功能部分拆分成独立的文件夹，每个功能模块都可以剥离本项目独立运行。**并且每个文件夹内都有一个更细致的readme.md**，来帮助开发者更好的理解，使用或修改这个功能模块。每个可单独执行的脚本(实现了 if \_\_name\_\_ == '\_\_main\_\_')，都有一个与之对应的示例.sh文件，从而更好帮助开发者理解单个脚本的使用方式。如果对代码的使用或拓展产生疑惑，欢迎提交PR~

analysis_of_previous_benchmark/ 主要用于对chatrag所涉及的5个数据集做出细粒度的打分。
data_processing/ 负责对原始数据进行清洗、混合过滤以及切块
eval/ 主要涉及我们的实验部分评测，包含嵌入-索引-评测子流程
generate/ 负责数据的生成
model_choice/ 负责我们的模型选型部分工作，其实这个模块和analysis_of_previous_benchmark功能上比较类似，可以考虑合并。由于数据集的结构差异我们为了方便还是分开了这两部分。
embedding/ cluster的高效实现，涉及文档嵌入化，FAISS INDEX ON GPU和greedy clustering
train/ 用于完成在三元组数据上的训练（anchor，positive，negatives），注意目前正例是唯一的，负例是可选多个。
sundries/ 一些杂项，包括上传数据集到huggingface, 处理过往的各种benchmark数据集等简易脚本


我们的主要生产流水线顺序与代码仓库的对应关系是：
data_process -> embedding -> generate


其中每个子阶段的主入口都应该是main.py，对应的启动示例可以参看main.sh，对应的参数都在arg_parser.py。



局限性:
we don't recommand using sglang (0.4.5) as inference backend for completely reproduce our pipeline (since some of models we used have not been supported by now, like GLM4), but for your own benchmark synthethis, you can choose the tool you familiar with as it worked well with your model.

API:
因为项目内部服务器限制，我们没有访问外部API。如果后续开发者们对这个功能感兴趣，可以提交仓库issue（也欢迎PR :)），我们将对OpenAI API类型的批量请求列为项目中的TODO （以第三种inference backend的方式）

硬件需求：
请注意，如果需要完成本项目中所有的实验，您至少需要有6张80G显存的显卡，以及约600G的内存（考虑到通常服务器内存配置为显存两倍以上，您只需要关注总显存大小即可）

训练：
目前仓库里的训练脚本比较基础，仅支持share encoder（即query和document的embedding模型共享参数），而不支持dual encoder（somewhat like dragon+）或LLM based encoder（like gte-Qwen）。如果需要更鲁棒，自定义的训练过程，我们推荐大家参考以下几个仓库：
dual encoder的训练可以参考facebook/dpr[https://github.com/facebookresearch/DPR], LLM的训练可以参考gte-Qwen的训练方式[https://huggingface.co/Alibaba-NLP/gte-Qwen2-7B-instruct#fine-tuning]，其依赖于一个外部库modelscope/ms-swift。同时基于sentencetransformers[https://github.com/UKPLab/sentence-transformers]训练也是可行的。


resources：
在审稿期间，为了避免潜在的破坏双盲，我们暂时不附着链接。仓库会在审稿结束之后将这些链接都贴上。

数据集：
用于检索的文档集合：
MTR-DOCUMENT
用于测试的数据集集合：
MTR-BENCH
用于训练的数据集：
MTR-TRAIN

模型：
MTR-MODERNBERT-BASE:
ChatQA-MODERNBERT-BASE: