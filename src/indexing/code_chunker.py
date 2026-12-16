"""Tree-sitter based AST code chunking for Java and Python at file and method granularity."""
from typing import List, Tuple

import tree_sitter_java as ts_java
import tree_sitter_python as ts_python
from tree_sitter import Language, Parser

from src.common.schema import CodeChunk
from src.preprocessing.query_parser import tokenize_identifiers

JAVA_LANG = Language(ts_java.language())
PY_LANG = Language(ts_python.language())


def _get_parser(language: str) -> Parser:
    if language == "java":
        return Parser(JAVA_LANG)
    if language == "python":
        return Parser(PY_LANG)
    raise ValueError(f"Unsupported language for tree-sitter chunking: {language}")


def _node_text(src_bytes: bytes, node) -> str:
    return src_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="ignore")


def _collect_java_chunks(file_path: str, source: str) -> Tuple[CodeChunk, List[CodeChunk]]:
    src_bytes = source.encode("utf-8", errors="ignore")
    tree = _get_parser("java").parse(src_bytes)
    lines = source.splitlines()

    class_names: List[str] = []
    method_names: List[str] = []
    comments: List[str] = []
    method_chunks: List[CodeChunk] = []

    def walk(node, cur_class: str = ""):
        ntype = node.type
        if ntype in ("line_comment", "block_comment"):
            comments.append(_node_text(src_bytes, node))
            return
        if ntype in ("class_declaration", "interface_declaration", "enum_declaration"):
            name_node = node.child_by_field_name("name")
            cname = _node_text(src_bytes, name_node) if name_node else cur_class
            if cname:
                class_names.append(cname)
            for ch in node.children:
                walk(ch, cname)
            return
        if ntype in ("method_declaration", "constructor_declaration"):
            name_node = node.child_by_field_name("name")
            mname = _node_text(src_bytes, name_node) if name_node else "<init>"
            method_names.append(mname)
            sline = node.start_point[0] + 1
            eline = node.end_point[0] + 1
            body_txt = _node_text(src_bytes, node)
            sig = body_txt.splitlines()[0].strip() if body_txt else mname
            qname = f"{cur_class}.{mname}" if cur_class else mname
            m_comments = []
            for ch in node.children:
                if ch.type in ("line_comment", "block_comment"):
                    m_comments.append(_node_text(src_bytes, ch))
            method_chunks.append(
                CodeChunk(
                    chunk_id=f"{file_path}::{qname}:{sline}",
                    file_path=file_path,
                    language="java",
                    granularity="method",
                    class_name=cur_class,
                    method_name=mname,
                    qualified_name=qname,
                    start_line=sline,
                    end_line=eline,
                    line_count=max(1, eline - sline + 1),
                    signature=sig,
                    comments="\n".join(m_comments),
                    identifiers=tokenize_identifiers(qname + " " + sig),
                    text=body_txt,
                )
            )
            return
        for ch in node.children:
            walk(ch, cur_class)

    walk(tree.root_node)
    file_chunk = CodeChunk(
        chunk_id=file_path,
        file_path=file_path,
        language="java",
        granularity="file",
        class_name=" ".join(dict.fromkeys(class_names)),
        method_name=" ".join(dict.fromkeys(method_names)),
        qualified_name=file_path,
        start_line=1,
        end_line=max(1, len(lines)),
        line_count=len(lines),
        signature="",
        comments="\n".join(comments),
        identifiers=list(dict.fromkeys(class_names + method_names)),
        text=source,
    )
    return file_chunk, method_chunks


def _collect_python_chunks(file_path: str, source: str) -> Tuple[CodeChunk, List[CodeChunk]]:
    src_bytes = source.encode("utf-8", errors="ignore")
    tree = _get_parser("python").parse(src_bytes)
    lines = source.splitlines()

    class_names: List[str] = []
    method_names: List[str] = []
    comments: List[str] = []
    method_chunks: List[CodeChunk] = []

    def walk(node, cur_class: str = ""):
        ntype = node.type
        if ntype == "comment":
            comments.append(_node_text(src_bytes, node))
            return
        if ntype == "class_definition":
            name_node = node.child_by_field_name("name")
            cname = _node_text(src_bytes, name_node) if name_node else cur_class
            if cname:
                class_names.append(cname)
            for ch in node.children:
                walk(ch, cname)
            return
        if ntype == "function_definition":
            name_node = node.child_by_field_name("name")
            fname = _node_text(src_bytes, name_node) if name_node else ""
            if fname:
                method_names.append(fname)
            sline = node.start_point[0] + 1
            eline = node.end_point[0] + 1
            body_txt = _node_text(src_bytes, node)
            sig = body_txt.splitlines()[0].strip() if body_txt else fname
            qname = f"{cur_class}.{fname}" if cur_class else fname
            m_comments = []
            # capture docstring if present
            body_node = node.child_by_field_name("body")
            if body_node and body_node.children:
                first_stmt = body_node.children[0]
                if first_stmt.type == "expression_statement" and first_stmt.children:
                    if first_stmt.children[0].type == "string":
                        m_comments.append(_node_text(src_bytes, first_stmt.children[0]))
            method_chunks.append(
                CodeChunk(
                    chunk_id=f"{file_path}::{qname}:{sline}",
                    file_path=file_path,
                    language="python",
                    granularity="method",
                    class_name=cur_class,
                    method_name=fname,
                    qualified_name=qname,
                    start_line=sline,
                    end_line=eline,
                    line_count=max(1, eline - sline + 1),
                    signature=sig,
                    comments="\n".join(m_comments),
                    identifiers=tokenize_identifiers(qname + " " + sig),
                    text=body_txt,
                )
            )
            return
        for ch in node.children:
            walk(ch, cur_class)

    walk(tree.root_node)
    file_chunk = CodeChunk(
        chunk_id=file_path,
        file_path=file_path,
        language="python",
        granularity="file",
        class_name=" ".join(dict.fromkeys(class_names)),
        method_name=" ".join(dict.fromkeys(method_names)),
        qualified_name=file_path,
        start_line=1,
        end_line=max(1, len(lines)),
        line_count=len(lines),
        signature="",
        comments="\n".join(comments),
        identifiers=list(dict.fromkeys(class_names + method_names)),
        text=source,
    )
    return file_chunk, method_chunks


def chunk_source_file(file_path: str, source: str, language: str) -> Tuple[CodeChunk, List[CodeChunk]]:
    """Parse source code with tree-sitter and return (file_chunk, method_chunks)."""
    if language == "java":
        return _collect_java_chunks(file_path, source)
    if language == "python":
        return _collect_python_chunks(file_path, source)
    raise ValueError(f"Unsupported language: {language}")
