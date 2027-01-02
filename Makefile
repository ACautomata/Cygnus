.PHONY: setup-server setup

# 交互式配置服务器所需的模型与数据集；额外脚本参数可通过 ARGS 传入，
# 例如：make setup-server ARGS="..."；ENV_FILE 等变量可直接写在 make 命令行上。
setup-server:
	bash tools/setup-server.sh $(ARGS)

setup: setup-server
