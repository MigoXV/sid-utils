from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

import gradio as gr
import numpy as np

from sid_utils.curd.collection.create import create_collection
from sid_utils.curd.vector.insert import insert_entities
from sid_utils.curd.vector.search import search_vectors
from sid_utils.inferencers.sid import Inferencer
from sid_utils.models.models import InsertEntity
from sid_utils.ui.audio import audio_from_input, load_wav_16k_mono, normalize_output_fields
from sid_utils.ui.config import UiDefaults


class SidMilvusUI:
    def __init__(self, defaults: UiDefaults):
        self.defaults = defaults

    def _infer_feature(
        self,
        audio: np.ndarray,
        sid_addr: str,
        vad_alg: str,
        sid_alg: str,
    ) -> np.ndarray:
        if not sid_addr:
            raise ValueError("SID_ADDR 未设置")
        infer = Inferencer(grpc_server_address=sid_addr, vad_alg=vad_alg, sid_alg=sid_alg)
        try:
            return infer.feature(audio)
        finally:
            infer.close()

    def on_create_collection(
        self,
        input_base_url: str,
        input_database: str,
        input_token: str,
        input_collection: str,
        input_dim: int,
        input_description: str,
    ) -> dict:
        if not input_base_url:
            return {"error": "MILVUS_BASE_URL 未设置"}
        try:
            return create_collection(
                collection_name=input_collection,
                dim=int(input_dim),
                base_url=input_base_url,
                database=input_database,
                token=input_token or None,
                description=input_description,
            )
        except Exception as exc:
            return {"error": str(exc)}

    def on_insert_audio(
        self,
        input_base_url: str,
        input_database: str,
        input_token: str,
        input_collection: str,
        input_sid_addr: str,
        input_vad_alg: str,
        input_sid_alg: str,
        input_entity_name: str,
        input_entity_type: int,
        input_audio: str,
    ) -> dict:
        if not input_base_url:
            return {"error": "MILVUS_BASE_URL 未设置"}
        if not input_audio:
            return {"error": "请选择音频文件"}
        if not input_entity_name:
            return {"error": "请输入 entity_name"}
        try:
            audio = load_wav_16k_mono(Path(input_audio))
            feat = self._infer_feature(audio, input_sid_addr, input_vad_alg, input_sid_alg)
            entity = InsertEntity(
                embedding=feat,
                entity_name=input_entity_name,
                entity_type=int(input_entity_type),
            )
            return insert_entities(
                collection_name=input_collection,
                entities=[entity],
                base_url=input_base_url,
                database=input_database,
                token=input_token or None,
            )
        except Exception as exc:
            return {"error": str(exc)}

    def on_search_audio(
        self,
        input_base_url: str,
        input_database: str,
        input_token: str,
        input_collection: str,
        input_sid_addr: str,
        input_vad_alg: str,
        input_sid_alg: str,
        input_anns_field: str,
        input_limit: int,
        input_output_fields: str,
        input_audio,
    ) -> dict:
        if not input_base_url:
            return {"error": "MILVUS_BASE_URL 未设置"}
        try:
            audio = audio_from_input(input_audio)
            feat = self._infer_feature(audio, input_sid_addr, input_vad_alg, input_sid_alg)
            return search_vectors(
                collection_name=input_collection,
                query_vectors=[feat],
                base_url=input_base_url,
                database=input_database,
                token=input_token or None,
                anns_field=input_anns_field,
                limit=int(input_limit),
                output_fields=normalize_output_fields(input_output_fields),
            )
        except Exception as exc:
            return {"error": str(exc)}

    def build(self) -> gr.Blocks:
        defaults = self.defaults

        with gr.Blocks(title="SID Utils Milvus UI") as demo:
            gr.Markdown("# SID Utils · Milvus 音频向量工具")
            gr.Markdown("包含创建集合、插入音频向量、音频检索三个功能。")

            # 通用配置区域
            gr.Markdown("## 通用配置")
            with gr.Row():
                common_base_url = gr.Textbox(
                    label="MILVUS_BASE_URL",
                    value=defaults.base_url,
                    placeholder="http://localhost:19530",
                )
                common_database = gr.Textbox(
                    label="MILVUS_DATABASE",
                    value=defaults.database,
                )
            with gr.Row():
                common_token = gr.Textbox(
                    label="MILVUS_TOKEN",
                    value=defaults.token,
                    type="password",
                )
                common_collection_name = gr.Textbox(
                    label="Collection Name",
                    value=defaults.collection_name,
                )
            with gr.Row():
                common_sid_addr = gr.Textbox(
                    label="SID_ADDR (gRPC)",
                    value=defaults.sid_addr,
                    placeholder="host:port",
                )
            
            with gr.Accordion("高级配置", open=False):
                with gr.Row():
                    common_vad_alg = gr.Textbox(
                        label="VAD_ALG",
                        value=defaults.vad_alg,
                    )
                    common_sid_alg = gr.Textbox(
                        label="SID_ALG",
                        value=defaults.sid_alg,
                    )

            with gr.Tab("创建集合"):
                with gr.Row():
                    create_dim = gr.Number(
                        label="向量维度",
                        value=defaults.dim,
                        precision=0,
                    )
                    create_description = gr.Textbox(label="描述", value="")
                create_button = gr.Button("创建集合")
                create_output = gr.JSON(label="返回结果")
                create_button.click(
                    self.on_create_collection,
                    inputs=[
                        common_base_url,
                        common_database,
                        common_token,
                        common_collection_name,
                        create_dim,
                        create_description,
                    ],
                    outputs=[create_output],
                )

            with gr.Tab("插入音频向量"):
                with gr.Row():
                    insert_entity_name = gr.Textbox(
                        label="Entity Name (实体名称)",
                        placeholder="请输入实体名称",
                    )
                    insert_entity_type = gr.Number(
                        label="entity_type",
                        value=0,
                        precision=0,
                    )
                insert_audio = gr.Audio(
                    label="音频文件",
                    sources=["upload", "microphone"],
                    type="filepath",
                )
                insert_button = gr.Button("插入向量")
                insert_output = gr.JSON(label="返回结果")
                insert_button.click(
                    self.on_insert_audio,
                    inputs=[
                        common_base_url,
                        common_database,
                        common_token,
                        common_collection_name,
                        common_sid_addr,
                        common_vad_alg,
                        common_sid_alg,
                        insert_entity_name,
                        insert_entity_type,
                        insert_audio,
                    ],
                    outputs=[insert_output],
                )

            with gr.Tab("音频检索"):
                with gr.Row():
                    search_anns_field = gr.Textbox(
                        label="anns_field",
                        value=defaults.anns_field,
                    )
                with gr.Row():
                    search_output_fields = gr.Textbox(
                        label="output_fields (逗号分隔)",
                        value=defaults.output_fields,
                    )
                    search_limit = gr.Number(
                        label="limit",
                        value=defaults.limit,
                        precision=0,
                    )
                search_audio = gr.Audio(
                    label="查询音频",
                    sources=["upload", "microphone"],
                    type="filepath",
                )
                search_button = gr.Button("查询相似向量")
                search_output = gr.JSON(label="返回结果")
                search_button.click(
                    self.on_search_audio,
                    inputs=[
                        common_base_url,
                        common_database,
                        common_token,
                        common_collection_name,
                        common_sid_addr,
                        common_vad_alg,
                        common_sid_alg,
                        search_anns_field,
                        search_limit,
                        search_output_fields,
                        search_audio,
                    ],
                    outputs=[search_output],
                )

        return demo


def build_ui(
    base_url: Optional[str] = None,
    database: Optional[str] = None,
    token: Optional[str] = None,
    collection_name: Optional[str] = None,
    sid_addr: Optional[str] = None,
) -> gr.Blocks:
    defaults = UiDefaults.from_env(
        base_url=base_url,
        database=database,
        token=token,
        collection_name=collection_name,
        sid_addr=sid_addr,
    )
    return SidMilvusUI(defaults).build()
