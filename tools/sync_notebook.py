import argparse
import ast
from pathlib import Path
import nbformat


class SyncNotebook:
    @staticmethod
    def declared_name(node):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            return node.name
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            if isinstance(node.targets[0], ast.Name):
                return node.targets[0].id
        return None

    @staticmethod
    def standalone_definition(path, name):
        source = path.read_text(encoding="utf-8")
        node = next(n for n in ast.parse(source).body if SyncNotebook.declared_name(n) == name)
        lines = ast.get_source_segment(source, node).splitlines()
        remove = set()
        for child in ast.walk(node):
            if isinstance(child, ast.ImportFrom) and child.level:
                remove.update(range(child.lineno - node.lineno, child.end_lineno - node.lineno + 1))
        result = "\n".join(line for index, line in enumerate(lines) if index not in remove)
        if name == "Settings":
            result = result.replace("PROJECT_ROOT = Path(__file__).resolve().parents[1]", "PROJECT_ROOT = PROJECT_ROOT")
            result = result.replace('JAVA_PATH = PROJECT_ROOT / "runtime/java/bin/java.exe"', 'JAVA_PATH = JAVA_EXECUTABLE or PROJECT_ROOT / "runtime/java/bin/java.exe"')
        return result

    @staticmethod
    def import_bindings(node):
        if isinstance(node, ast.Import):
            return {(item.name, None, item.asname) for item in node.names}
        if isinstance(node, ast.ImportFrom) and not node.level:
            return {(node.module, item.name, item.asname) for item in node.names}
        return set()

    @staticmethod
    def sync_notebook(root, check_only=False):
        root = Path(root).resolve()
        path = root / "BIL545_Project1_Diabetes.ipynb"
        notebook = nbformat.read(path, as_version=4)
        source_map = notebook.metadata.get("source_map")
        if not source_map:
            raise ValueError("Notebook'un kaynak eşleştirme bilgisi bulunamadı.")
        changes = []
        seen = set()
        bindings = set()
        for cell in notebook.cells:
            if cell.cell_type != "code":
                continue
            source = cell.source
            tree = ast.parse(source.replace("%matplotlib inline", ""))
            edits = []
            offsets = [0]
            for line in source.splitlines(keepends=True):
                offsets.append(offsets[-1] + len(line))
            for node in tree.body:
                bindings.update(SyncNotebook.import_bindings(node))
                name = SyncNotebook.declared_name(node)
                if name not in source_map:
                    continue
                seen.add(name)
                expected = SyncNotebook.standalone_definition(root / source_map[name], name)
                if ast.get_source_segment(source, node) != expected:
                    start = offsets[node.lineno - 1]
                    final_line = source.splitlines(keepends=True)[node.end_lineno - 1]
                    final_prefix = final_line.encode("utf-8")[:node.end_col_offset].decode("utf-8")
                    end = offsets[node.end_lineno - 1] + len(final_prefix)
                    edits.append((start, end, expected))
                    changes.append(name)
            for start, end, replacement in reversed(edits):
                source = source[:start] + replacement + source[end:]
            cell.source = source
        missing = set(source_map) - seen
        if missing:
            raise ValueError("Notebook'ta kaynak tanımı eksik: " + ", ".join(sorted(missing)))

        extra_imports = []
        for filename in sorted(set(source_map.values())):
            source = (root / filename).read_text(encoding="utf-8")
            for node in ast.parse(source).body:
                if not isinstance(node, (ast.Import, ast.ImportFrom)):
                    continue
                if isinstance(node, ast.ImportFrom) and (node.level or node.module == "src" or (node.module or "").startswith("src.")):
                    continue
                needed = SyncNotebook.import_bindings(node)
                if needed - bindings:
                    extra_imports.append(ast.get_source_segment(source, node))
                    bindings.update(needed)
        if extra_imports:
            cell = next(c for c in notebook.cells if c.metadata.get("analysis_imports"))
            cell.source = "\n".join(extra_imports) + "\n" + cell.source
            changes.append("imports")
        if changes and not check_only:
            for cell in notebook.cells:
                if cell.cell_type == "code":
                    cell.execution_count = None
                    cell.outputs = []
            nbformat.write(notebook, path)
        return changes

    @staticmethod
    def main():
        parser = argparse.ArgumentParser(description='Python tanımlarını ilgili notebook hücreleriyle eşler; deney hücrelerini korur.')
        parser.add_argument('--check', action='store_true', help='Dosyayı değiştirmeden eşleşmeyi kontrol et.')
        arguments = parser.parse_args()
        differences = SyncNotebook.sync_notebook(Path(__file__).resolve().parents[1], arguments.check)
        print('Eşleşme güncel.' if not differences else 'Değişen tanımlar: ' + ', '.join(differences))
        raise SystemExit(1 if arguments.check and differences else 0)


if __name__ == "__main__":
    SyncNotebook.main()
