from __future__ import annotations

import typer

from sid_utils.ui.app import build_ui

app = typer.Typer(help="SID Utils CLI")


@app.command()
def ui(
    host: str = typer.Option("0.0.0.0", help="UI 监听地址"),
    port: int = typer.Option(7860, envvar="SID_UI_PORT", help="UI 监听端口"),
    share: bool = typer.Option(False, help="是否开启 gradio 分享链接"),
    base_url: str = typer.Option("", envvar="MILVUS_BASE_URL", help="Milvus REST URL"),
    database: str = typer.Option("default", envvar="MILVUS_DATABASE", help="Milvus 数据库名称"),
    token: str = typer.Option("", envvar="MILVUS_TOKEN", help="Milvus Token"),
    collection_name: str = typer.Option(
        "test01", envvar="MILVUS_COLLECTION", help="默认集合名"
    ),
    sid_addr: str = typer.Option("", envvar="SID_ADDR", help="SID gRPC 地址"),
):
    demo = build_ui(
        base_url=base_url,
        database=database,
        token=token,
        collection_name=collection_name,
        sid_addr=sid_addr,
    )
    demo.launch(server_name=host, server_port=port, share=share)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
