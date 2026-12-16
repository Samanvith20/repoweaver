
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from tree_sitter_languages import get_parser

from ...config.config import config
from repoweaver.observability.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------
# 1. LANGUAGE CONFIGURATION
# ---------------------------------------------------------

EXTENSION_TO_LANGUAGE = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".cpp": "cpp",
    ".c": "c",
    ".cs": "c_sharp",
    ".rb": "ruby",
    ".php": "php",
    ".swift": "swift",
    ".kt": "kotlin",
    ".sh": "bash",
}

TEXT_EXTENSIONS = {
    ".md", ".txt", ".yaml", ".yml", ".json", ".toml"
}

ALL_EXTENSIONS = set(EXTENSION_TO_LANGUAGE) | TEXT_EXTENSIONS

INDEXING_CONFIG = config.get("indexing", {})
CHUNK_SIZE = int(INDEXING_CONFIG.get("chunk_size", 50))
CHUNK_OVERLAP = int(INDEXING_CONFIG.get("chunk_overlap", 10))
MAX_FILE_SIZE_MB = INDEXING_CONFIG.get("max_file_size_mb", 5)
DEFAULT_SKIP_DIRS = {
    ".venv",
    "venv",
    "__pycache__",
    ".git",
    "node_modules",
    "dist",
    "build",
    ".next",
    ".pytest_cache",
    ".mypy_cache",
}
SKIP_DIRS = set(INDEXING_CONFIG.get("skip_dirs", DEFAULT_SKIP_DIRS))


# ---------------------------------------------------------
# 2. NODE TYPE CONFIGURATION
# ---------------------------------------------------------

# Initial mappings. These must be validated against
# the actual grammar for each supported language.

NODE_TYPE_MAPPING = {
    "class_definition": "class",
    "class_declaration": "class",

    "function_definition": "function",
    "function_declaration": "function",
    "function_item": "function",

    "method_definition": "method",
    "method_declaration": "method",

    "constructor_declaration": "constructor",
    "interface_declaration": "interface",
}


# ---------------------------------------------------------
# 3. DATA MODELS
# ---------------------------------------------------------

@dataclass
class CodeSymbol:
    id: str
    name: str
    type: str
    node_type: str

    start_byte: int
    end_byte: int

    start_line: int
    end_line: int

    parent_id: str | None = None
    parent_name: str | None = None
    parent_type: str | None = None


@dataclass
class ParsedChunk:
    id: str
    name: str
    type: str
    content: str
    source: str

    language: str
    node_type: str

    start_line: int
    end_line: int

    start_byte: int
    end_byte: int

    parent_name: str | None = None
    parent_type: str | None = None
    parent_id: str | None = None


# ---------------------------------------------------------
# 4. SOURCE POSITION UTILITIES
# ---------------------------------------------------------

def get_line_range(node):
    """
    Convert Tree-sitter's zero-based positions
    into human-readable one-based inclusive lines.
    """

    start_line = node.start_point[0] + 1

    end_line = node.end_point[0]

    if node.end_point[1] > 0:
        end_line += 1

    return start_line, max(start_line, end_line)


def get_node_content(node, source_bytes):
    """
    Extract exact source using Tree-sitter byte boundaries.
    """

    return source_bytes[
        node.start_byte:node.end_byte
    ].decode("utf-8", errors="replace")


# ---------------------------------------------------------
# 5. SYMBOL NAME EXTRACTION
# ---------------------------------------------------------

def extract_name(node, source_bytes, language_name):
    """
    Extract symbol names using language-aware syntax rules.

    This is an initial implementation. Different grammars
    require additional rules for special constructs.
    """

    for child in node.children:

        if child.type in (
            "identifier",
            "name",
            "property_identifier",
            "type_identifier",
        ):
            return get_node_content(child, source_bytes)

    # JavaScript/TypeScript arrow functions are commonly
    # wrapped by a variable_declarator.
    if node.type == "arrow_function":
        parent = node.parent

        if parent and parent.type == "variable_declarator":
            for child in parent.children:
                if child.type in (
                    "identifier",
                    "property_identifier",
                ):
                    return get_node_content(child, source_bytes)

    return f"anonymous_{node.type}"


# ---------------------------------------------------------
# 6. SYMBOL EXTRACTION
# ---------------------------------------------------------

def extract_symbols(root_node, source_bytes, language_name):
    """
    Discover all supported symbols.

    Unlike the original _walk(), this does not stop when
    it encounters a class. It continues into child nodes
    to discover methods and nested structures.
    """

    symbols = []

    def walk(node, parent=None):

        symbol_type = NODE_TYPE_MAPPING.get(node.type)

        current_parent = parent

        if symbol_type:

            name = extract_name(
                node,
                source_bytes,
                language_name,
            )

            start_line, end_line = get_line_range(node)

            # Stable identifier for unchanged source symbols.
            identity = (
                f"{language_name}:"
                f"{node.type}:"
                f"{name}:"
                f"{node.start_byte}:"
                f"{node.end_byte}"
            )

            symbol_id = sha256(
                identity.encode()
            ).hexdigest()

            symbol = CodeSymbol(
                id=symbol_id,
                name=name,
                type=symbol_type,
                node_type=node.type,
                start_byte=node.start_byte,
                end_byte=node.end_byte,
                start_line=start_line,
                end_line=end_line,
                parent_id=parent.id if parent else None,
                parent_name=parent.name if parent else None,
                parent_type=parent.type if parent else None,
            )

            symbols.append(symbol)
            current_parent = symbol

        for child in node.children:
            walk(child, current_parent)

    walk(root_node)

    return symbols


# ---------------------------------------------------------
# 7. HIERARCHICAL CHUNK CREATION
# ---------------------------------------------------------

def build_chunks(symbols, source_bytes, filepath, language):
    """
    Convert discovered symbols into embedding chunks.

    Current policy:
    - Classes are retained as symbols, not embedded by default.
    - Methods become individual chunks.
    - Standalone functions become individual chunks.
    - Nested functions remain inside their parent function.
    """

    chunks = []

    for symbol in symbols:

        # We retain the class symbol and its boundaries.
        # We do not embed the entire class by default.
        if symbol.type in ("class", "interface"):
            continue

        # Avoid overlapping chunks for nested functions
        # in this initial version.
        if symbol.parent_type == "function":
            continue

        content = source_bytes[
            symbol.start_byte:symbol.end_byte
        ].decode("utf-8", errors="replace")

        chunk_type = (
            "method"
            if symbol.parent_type == "class"
            else symbol.type
        )

        chunks.append(
            ParsedChunk(
                id=symbol.id,
                name=symbol.name,
                type=chunk_type,
                content=content,
                source=filepath,
                language=language,
                node_type=symbol.node_type,
                start_line=symbol.start_line,
                end_line=symbol.end_line,
                start_byte=symbol.start_byte,
                end_byte=symbol.end_byte,
                parent_name=symbol.parent_name,
                parent_type=symbol.parent_type,
                parent_id=symbol.parent_id,
            )
        )

    return chunks


# ---------------------------------------------------------
# 8. MAIN TREE-SITTER PARSER
# ---------------------------------------------------------

def _parse_with_treesitter(
    source_bytes: bytes,
    filepath: str,
    language_name: str,
):
    """
    Parse a source file, extract its symbols,
    and apply hierarchical chunking.
    """

    logger.info(
        f"Parsing {language_name} file: {filepath}"
    )

    parser = get_parser(language_name)

    tree = parser.parse(source_bytes)

    if tree.root_node.has_error:
        logger.warning(
            f"Syntax errors detected in {filepath}"
        )

    symbols = extract_symbols(
        tree.root_node,
        source_bytes,
        language_name,
    )

    chunks = build_chunks(
        symbols,
        source_bytes,
        filepath,
        language_name,
    )

    logger.info(
        f"Discovered {len(symbols)} symbols "
        f"and generated {len(chunks)} chunks "
        f"from {filepath}"
    )

    # Keep symbols available for hierarchy reconstruction.
    return chunks, symbols


# ---------------------------------------------------------
# 9. TEXT FILE CHUNKING
# ---------------------------------------------------------

def _sliding_window(lines, filepath):
    """
    Split text/config files using overlapping line windows.
    """

    if not lines:
        return []

    if CHUNK_SIZE <= 0 or CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError(
            "indexing.chunk_size must be positive and chunk_overlap must be "
            "between zero and chunk_size - 1"
        )

    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP

    for index, start in enumerate(
        range(0, len(lines), step)
    ):

        end = min(start + CHUNK_SIZE, len(lines))

        content = "\n".join(
            lines[start:end]
        ).strip()

        if content:

            chunks.append(
                ParsedChunk(
                    id=f"{filepath}:chunk_{index}",
                    name=f"chunk_{index}",
                    type="block",
                    content=content,
                    source=filepath,
                    language="text",
                    node_type="text_block",
                    start_line=start + 1,
                    end_line=end,
                    start_byte=0,
                    end_byte=0,
                )
            )

        if end == len(lines):
            break

    return chunks


# ---------------------------------------------------------
# 10. FILE ROUTING
# ---------------------------------------------------------

def parse_file(filepath: str):
    """
    Route a file to Tree-sitter or text chunking.
    """

    path = Path(filepath)
    ext = path.suffix.lower()

    if ext not in ALL_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext}")

    if MAX_FILE_SIZE_MB is not None:
        max_size_bytes = int(float(MAX_FILE_SIZE_MB) * 1024 * 1024)
        if max_size_bytes <= 0:
            raise ValueError("indexing.max_file_size_mb must be positive or null")
        if path.stat().st_size > max_size_bytes:
            raise ValueError(
                f"File exceeds the configured {MAX_FILE_SIZE_MB} MB limit: "
                f"{filepath}"
            )

    if ext in TEXT_EXTENSIONS:

        lines = path.read_text(
            encoding="utf-8",
            errors="replace",
        ).splitlines()

        return _sliding_window(lines, filepath), []

    language_name = EXTENSION_TO_LANGUAGE[ext]

    source_bytes = path.read_bytes()

    return _parse_with_treesitter(
        source_bytes,
        filepath,
        language_name,
    )


# ---------------------------------------------------------
# 11. REPOSITORY FILE DISCOVERY
# ---------------------------------------------------------

def get_source_files(
    repo_path: str,
    skip_dirs: list[str] | None = None,
):
    """
    Find supported source files without indexing
    build directories and virtual environments.
    """

    skip = SKIP_DIRS if skip_dirs is None else set(skip_dirs)

    root = Path(repo_path)

    for path in root.rglob("*"):

        if not path.is_file():
            continue

        relative_path = path.relative_to(root)

        if any(
            part in skip
            for part in relative_path.parts[:-1]
        ):
            continue

        if path.suffix.lower() in ALL_EXTENSIONS:
            yield str(path)
