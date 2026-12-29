from __future__ import annotations

import os
import re
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from random import shuffle

from anki import hooks
from anki.collection import Collection
from anki.utils import ids2str
from aqt import gui_hooks, mw
from aqt.operations import QueryOp
from aqt.qt import (
    QAction,
    QCheckBox,
    QComboBox,
    QDesktopServices,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QRadioButton,
    QSignalBlocker,
    QSize,
    QSizePolicy,
    QSpinBox,
    QStyle,
    Qt,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTimer,
    QToolButton,
    QUrl,
    QVBoxLayout,
    QWidget,
)
from aqt.sound import av_player
from aqt.utils import askUser, qconnect, showInfo, showWarning, tooltip

from .audio import normalize_audio, probe_loudness, reference_loudness
from .backups import BackupStore, is_media_filename
from .batch_dialog import BatchProgressDialog
from .processing import (
    MAX_WORKERS, BatchControl, process_files_worker, processing_config_ready, reference_stamp, resolve_ffmpeg, worker_count,
)


ADDON_DIR = Path(__file__).resolve().parent
USER_FILES_DIR = ADDON_DIR / "user_files"
SOUND_RE = re.compile(r"\[sound:([^\]]+)\]", re.IGNORECASE)
LUFS_HELP = (
    "未选参考音频字段，或参考音频无法测量时，使用这里的响度。",
    "LUFS 衡量整段音频的平均听感响度。例如，−18 LUFS 比 −22 LUFS 更响。设有可用参考时，以同一笔记的参考音频响度为准。",
)

_pending_files: dict[str, set[str]] = {}
_pending_manual_files: set[str] = set()
_pending_context: tuple[Collection, dict] | None = None
_active_batch: tuple[Collection, BatchControl] | None = None
_processing_window: BatchProgressDialog | None = None
_settings_dialog = None


def get_config() -> dict:
    config = mw.addonManager.getConfig(__name__) or {}

    try:
        target_lufs = float(config.get("target_lufs"))
    except (TypeError, ValueError):
        target_lufs = None
    if target_lufs is not None and not -70.0 <= target_lufs <= -5.0:
        target_lufs = None

    try:
        processing_workers = max(0, min(MAX_WORKERS, int(config.get("processing_workers", 0))))
    except (TypeError, ValueError, OverflowError):
        processing_workers = 0

    raw_rules = config.get("deck_rules")
    if raw_rules is None:
        deck = str(config.get("target_deck") or "").strip()
        field = str(config.get("field_name") or "").strip()
        raw_rules = {}
        if deck or field:
            raw_rules[deck] = {"field_name": field, "include_subdecks": config.get("include_subdecks", True)}
    rules = {}
    if isinstance(raw_rules, dict):
        for deck, rule in raw_rules.items():
            if isinstance(rule, dict):
                names = rule.get("field_names", [str(rule.get("field_name") or "").strip()])
                if not isinstance(names, list):
                    names = []
                field_names = list(dict.fromkeys(
                    name for name in names if isinstance(name, str) and name.strip()
                ))
                reference_field = str(rule.get("reference_field") or "").strip()
                rules[deck.strip()] = {
                    "field_names": field_names,
                    "reference_field": reference_field if reference_field not in field_names else "",
                    "include_subdecks": bool(rule.get("include_subdecks", False)),
                }

    return {
        "deck_rules": rules,
        "target_lufs": target_lufs,
        "true_peak": max(-9.0, min(0.0, float(config.get("true_peak", -1.5)))),
        "target_lra": float(config.get("target_lra", 7.0)),
        "dual_mono": bool(config.get("dual_mono", True)),
        "auto_process_new_audio": bool(config.get("auto_process_new_audio", True)),
        "backup_originals": bool(config.get("backup_originals", True)),
        "ffmpeg_path": str(config.get("ffmpeg_path", "ffmpeg")),
        "processing_workers": processing_workers,
        "delay_ms": int(config.get("delay_ms", 1000)),
    }


def write_config(config: dict) -> None:
    mw.addonManager.writeConfig(__name__, config)


def backup_store_for(col: Collection) -> BackupStore:
    store = BackupStore(USER_FILES_DIR, Path(col.media.dir()))
    if store.legacy_unassigned() and len(mw.pm.profiles()) == 1:
        store.associate_legacy()
    return store


def extract_audio_files(value: str) -> set[str]:
    return {name for name in SOUND_RE.findall(value or "") if is_media_filename(name)}


def audio_from_fields(note, field_names: Iterable[str]) -> set[str]:
    files = set()
    for name in field_names:
        if name in note:
            files.update(extract_audio_files(note[name]))
    return files


def rule_for_deck(deck_name: str, rules: dict) -> dict | None:
    name = deck_name
    while name:
        rule = rules.get(name)
        if rule and rule["field_names"] and (name == deck_name or rule["include_subdecks"]):
            return rule
        name = name.rpartition("::")[0]
    return None


def _start_pending_worker() -> None:
    global _active_batch, _pending_context, _processing_window
    if _active_batch is not None or _pending_context is None:
        return

    col, config = _pending_context
    _pending_context = None
    filenames = _pending_files.copy()
    _pending_files.clear()
    manual_files = _pending_manual_files.copy()
    _pending_manual_files.clear()
    if col is not mw.col or config != get_config():
        if manual_files and col is mw.col:
            showInfo("设置已更改，请重新发起批量处理。")
        return
    try:
        store = backup_store_for(col)
    except OSError as exc:
        showWarning(f"无法读取音频备份信息\n{exc}")
        return
    control = BatchControl(len(filenames))
    _active_batch = (col, control)
    progress = None
    if manual_files:
        if _processing_window is not None:
            _processing_window.close()
            _processing_window.deleteLater()
        progress = BatchProgressDialog(mw, control, min(worker_count(config), len(filenames)))
        _processing_window = progress
        progress.show()

    def task():
        return process_files_worker(filenames, store, config, manual_files, control=control)

    def done(future):
        global _active_batch
        _active_batch = None
        try:
            if mw.col is not col or (progress is not None and progress is not _processing_window):
                if progress is not None:
                    progress.deleteLater()
                return
            result = future.result()
            if progress is not None:
                progress.finish_processing(result)
            elif result["state_error"] or result["errors"]:
                errors = result["errors"][:5]
                if result["state_error"]:
                    errors.insert(0, f'保存处理记录失败 · {result["state_error"]}')
                showWarning("SentenceAudio 响度处理出现错误\n\n" + "\n".join(errors))
        except Exception as exc:
            if progress is not None:
                progress.finish_processing(error=str(exc))
            elif mw.col is col:
                showWarning(f"SentenceAudio 响度处理失败\n\n{exc}")
        finally:
            if _pending_context is not None:
                QTimer.singleShot(0, _start_pending_worker)

    # Only the initial scan uses the collection executor. Conversions use the captured media directory.
    mw.taskman.run_in_background(task, done, uses_collection=False)


def stop_processing_on_close(_collection=None) -> None:
    global _pending_context, _processing_window
    _pending_context = None
    _pending_files.clear()
    _pending_manual_files.clear()
    if _active_batch is not None:
        _active_batch[1].cancel.set()
    if _processing_window is not None:
        _processing_window.hide()
        if _processing_window.finished_processing:
            _processing_window.deleteLater()
        _processing_window = None


def show_processing_progress() -> None:
    if _processing_window is None:
        tooltip("当前没有批处理进度可显示。")
        return
    _processing_window.showNormal()
    _processing_window.raise_()
    _processing_window.activateWindow()


def enqueue_files(
    col: Collection, filenames: dict[str, set[str]], config: dict, *, manual_notification: bool = False
) -> None:
    global _pending_context
    if col is not mw.col or config != get_config():
        if manual_notification and col is mw.col:
            showInfo("设置已更改，请重新发起批量处理。")
        return
    context = (col, config)
    if _pending_context != context:
        _pending_files.clear()
        _pending_manual_files.clear()
        _pending_context = context
    if manual_notification:
        _pending_files.update(filenames)
        _pending_manual_files.update(filenames)
    else:
        _pending_files.update((name, refs) for name, refs in filenames.items() if name not in _pending_manual_files)
    delay = 0 if manual_notification else max(0, config["delay_ms"])
    QTimer.singleShot(delay, _start_pending_worker)


def schedule_files_from_hook(col: Collection, filenames: dict[str, set[str]], config: dict) -> None:
    active_col = mw.col
    if filenames and active_col is not None and col == active_col:
        mw.taskman.run_on_main(lambda: enqueue_files(active_col, filenames, config))


def on_note_will_be_added(col: Collection, note, _deck_id) -> None:
    config = get_config()
    if col is not mw.col or not config["auto_process_new_audio"] or not processing_config_ready(config):
        return

    def collect():
        return audio_from_note(note, config) if mw.col is col and note.id else {}

    def done(future):
        if mw.col is not col:
            return
        try:
            files = future.result()
        except Exception as exc:
            showWarning(f"SentenceAudio 无法读取新笔记的牌组：\n\n{exc}")
            return
        if files:
            enqueue_files(col, files, config)

    def submit():
        if mw.col is col and config == get_config():
            mw.taskman.run_in_background(collect, done)

    # Read the actual card decks after the add, including template overrides.
    mw.taskman.run_on_main(lambda: QTimer.singleShot(0, submit))


def on_note_will_flush(note) -> None:
    if not getattr(note, "id", 0):
        return
    config = get_config()
    if not config["auto_process_new_audio"] or not processing_config_ready(config):
        return
    schedule_files_from_hook(note.col, audio_from_note(note, config), config)


def audio_from_note_rules(note, rules: Iterable[dict], files: dict[str, set[str]]) -> None:
    for rule in rules:
        references = audio_from_fields(note, (rule.get("reference_field", ""),))
        for name in audio_from_fields(note, rule["field_names"]):
            files[name].update(references)


def audio_from_note(note, config: dict) -> dict[str, set[str]]:
    col = note.col
    matching = []
    rules = config["deck_rules"]
    for card in note.cards():
        rule = rule_for_deck(col.decks.name(card.did), rules)
        if rule is None and card.odid:
            rule = rule_for_deck(col.decks.name(card.odid), rules)
        if rule and rule not in matching:
            matching.append(rule)
    files = defaultdict(set)
    audio_from_note_rules(note, matching, files)
    return files


def rules_by_matching_note(col: Collection, rules: dict) -> tuple[dict[int, list[dict]], int]:
    rules_by_id = {}
    for deck in col.decks.all_names_and_ids():
        rule = rule_for_deck(deck.name, rules)
        if rule:
            rules_by_id[deck.id] = rule
    if not rules_by_id:
        return {}, 0

    # Anki stores a filtered card's home deck in odid.
    deck_ids = ids2str(list(rules_by_id))
    cards = col.db.all(f"select nid, did, odid from cards where did in {deck_ids} or odid in {deck_ids}")
    rules_by_note = defaultdict(list)
    for nid, did, odid in cards:
        rule = rules_by_id.get(did) or rules_by_id[odid]
        if rule not in rules_by_note[nid]:
            rules_by_note[nid].append(rule)
    return rules_by_note, len(cards)


def collect_existing_audio(col: Collection, config: dict) -> dict:
    rules_by_note, card_count = rules_by_matching_note(col, config["deck_rules"])
    files = defaultdict(set)
    for nid, rules in rules_by_note.items():
        audio_from_note_rules(col.get_note(nid), rules, files)

    return {"cards": card_count, "notes": len(rules_by_note), "files": files}


def pick_audio_samples(
    col: Collection, deck: str, field: str, reference_field: str, count: int, previous: set[str]
) -> list[tuple[Path, tuple[Path, ...]]]:
    rules = {deck: {"field_names": [field], "include_subdecks": False}}
    rules_by_note, _ = rules_by_matching_note(col, rules)
    notes = list(rules_by_note)
    shuffle(notes)
    media_dir = Path(col.media.dir())
    seen = set()
    picked = []
    fallback = []
    for nid in notes:
        note = col.get_note(nid)
        files = list(audio_from_fields(note, (field,)))
        references = audio_from_fields(note, (reference_field,))
        shuffle(files)
        for name in files:
            if name in seen:
                continue
            seen.add(name)
            path = media_dir / name
            if not path.is_file():
                continue
            sample = path, tuple(media_dir / ref for ref in sorted(references - {name}))
            if name in previous:
                fallback.append(sample)
                continue
            picked.append(sample)
            if len(picked) == count:
                return picked
    return picked + fallback[:count - len(picked)]


def process_existing_now() -> None:
    col = mw.col
    if col is None:
        showWarning("当前没有打开 Anki 集合。")
        return
    if _processing_window is not None and not _processing_window.finished_processing:
        show_processing_progress()
        return
    if _pending_manual_files:
        tooltip("批处理已排队，将在当前处理完成后开始。", period=4000)
        return

    config = get_config()
    if not processing_config_ready(config):
        showWarning("请先在插件设置中选择牌组和音频字段，并填写固定响度。")
        return
    if not resolve_ffmpeg(config["ffmpeg_path"]):
        showWarning("找不到 FFmpeg。请在高级设置中选择 FFmpeg 可执行文件。")
        return

    def success(result: dict) -> None:
        if col is not mw.col:
            return
        if config != get_config():
            showInfo("设置已更改，请重新发起批量处理。")
            return
        files = result["files"]
        if not files:
            showInfo(
                f'已扫描 {result["cards"]} 张卡、{result["notes"]} 条笔记。\n'
                "没有在所选音频字段中找到文件。"
            )
            return
        if not askUser(
            f"在所选字段中找到 {len(files)} 个音频文件名。处理后会用原文件名写回 Anki 媒体目录。\n\n开始处理？",
            parent=mw,
            defaultno=True,
            title="批量处理现有音频",
        ):
            return
        if _active_batch is not None:
            tooltip("批处理已排队，将在当前处理完成后开始。", period=4000)
        enqueue_files(col, files, config, manual_notification=True)

    QueryOp(parent=mw, op=lambda col: collect_existing_audio(col, config), success=success).with_progress("正在扫描目标牌组…").run_in_background()


def all_deck_names() -> list[str]:
    if mw.col is None:
        return []
    try:
        items = list(mw.col.decks.all_names_and_ids())
        return sorted((item.name for item in items), key=str.casefold)
    except Exception:
        try:
            return sorted(mw.col.decks.all_names(), key=str.casefold)
        except Exception:
            return []


def all_field_names() -> list[str]:
    if mw.col is None:
        return []
    names: set[str] = set()
    try:
        for model in mw.col.models.all():
            for field in model.get("flds", []):
                name = field.get("name")
                if name:
                    names.add(str(name))
    except Exception:
        pass
    return sorted(names, key=str.casefold)


def information_button(title: str, detail: str, parent: QWidget) -> QToolButton:
    info = QToolButton()
    info.setIcon(info.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxInformation))
    info.setIconSize(QSize(16, 16))
    info.setAutoRaise(True)
    info.setAccessibleName(f"{title}说明")
    info.setToolTip(detail)
    qconnect(info.clicked, lambda: showInfo(detail, parent=parent))
    return info


class HintLabel(QLabel):
    """Word-wrapped label that keeps its minimum height aligned with QFormLayout width."""

    def __init__(self, text: str = ""):
        super().__init__(text)
        self.setWordWrap(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self._relayout_timer = QTimer(self)
        self._relayout_timer.setSingleShot(True)
        self._relayout_timer.setInterval(0)
        qconnect(self._relayout_timer.timeout, self._relayout_ancestors)

    def _relayout_ancestors(self) -> None:
        widget = self.parentWidget()
        while widget is not None:
            layout = widget.layout()
            if layout is not None:
                layout.invalidate()
                layout.activate()
            if widget.isWindow():
                break
            widget = widget.parentWidget()

    def _sync_minimum_height(self) -> None:
        width = self.width()
        if width <= 0:
            return
        previous_height = self.minimumHeight()
        # QLabel.heightForWidth() clamps its result to the current minimum height.
        self.setMinimumHeight(0)
        needed = max(0, self.heightForWidth(width)) if self.text() else 0
        self.setMinimumHeight(needed)
        if needed != previous_height:
            self.updateGeometry()
            # Qt's QFormLayout caches row heights during resize; schedule a pass after resizeEvent.
            self._relayout_timer.start()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self._sync_minimum_height()

    def setText(self, text: str) -> None:
        super().setText(text)
        self._sync_minimum_height()


def add_parameter_row(form: QFormLayout, title: str, control: QWidget, summary: str, detail: str) -> None:
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
    caption = QWidget()
    caption_row = QHBoxLayout(caption)
    caption_row.setContentsMargins(0, 0, 0, 0)
    caption_row.setSpacing(4)
    label = QLabel(title)
    label.setBuddy(control)
    caption_row.addWidget(label)
    caption_row.addWidget(information_button(title, detail, form.parentWidget()))

    # Wrap control + HintLabel in a QWidget rather than a nested QVBoxLayout:
    # on macOS Qt 6, QFormLayout miscomputes height-for-width and clips wrapped hints.
    container = QWidget()
    container.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
    value = QVBoxLayout(container)
    value.setContentsMargins(0, 0, 0, 0)
    value.setSpacing(4)
    value.addWidget(control)
    value.addWidget(HintLabel(summary))
    form.addRow(caption, container)


def add_advanced_loudness_rows(form: QFormLayout) -> tuple[QDoubleSpinBox, QDoubleSpinBox, QCheckBox]:
    true_peak = QDoubleSpinBox()
    true_peak.setRange(-9.0, 0.0)
    true_peak.setDecimals(1)
    true_peak.setSingleStep(0.5)
    true_peak.setSuffix(" dBTP")
    add_parameter_row(
        form, "True Peak", true_peak,
        "给声音最响的一瞬间留出余量。",
        "True Peak 是音频的真峰值上限。上限越低，留给编码和播放的余量越大。",
    )

    lra = QDoubleSpinBox()
    lra.setRange(1.0, 50.0)
    lra.setDecimals(1)
    lra.setSingleStep(0.5)
    lra.setSuffix(" LU")
    add_parameter_row(
        form, "目标 LRA", lra,
        "用来设定轻声和响声之间的响度差距。",
        "LRA 指响度范围。FFmpeg 在能直接调整增益时会保留音频原有的动态。",
    )

    dual_mono = QCheckBox("启用单声道响度补偿")
    add_parameter_row(
        form, "Dual Mono", dual_mono,
        "按单声道音频在耳机两边播放时的听感测量。",
        "仅补偿单声道音频的响度测量。导出时保留原始声道数。",
    )
    return true_peak, lra, dual_mono


@dataclass(frozen=True)
class PreviewSample:
    name: str
    snapshot: Path
    from_backup: bool
    references: tuple[Path, ...]


@dataclass(frozen=True)
class PreviewResult:
    settings: dict
    path: Path
    actual: float
    target: float
    from_reference: bool


class AudioPreview(QWidget):
    def __init__(self, settings: SettingsDialog):
        super().__init__(settings)
        self.settings = settings
        self._collection = mw.col
        self._temp = None
        self._samples: list[PreviewSample] = []
        self._sample_reference_field = ""
        self._rendered: dict[Path, PreviewResult] = {}
        self._original_levels: dict[tuple[Path, str, bool], float | None] = {}
        self._busy = False
        self._closed = False
        self._legacy_playing = False

        layout = QVBoxLayout(self)
        intro = QLabel("每次从所选牌组的一个字段中抽样。试听使用临时副本。")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        panels = QHBoxLayout()
        panels.addWidget(self._sample_panel(), 1)
        panels.addWidget(self._parameter_panel(), 1)
        layout.addLayout(panels, 1)

        playback = QHBoxLayout()
        self.original_button = QPushButton("播放原始音频")
        self.processed_button = QPushButton("播放处理后音频")
        self.stop_button = QPushButton("停止")
        qconnect(self.original_button.clicked, self._play_original)
        qconnect(self.processed_button.clicked, self._play_processed)
        qconnect(self.stop_button.clicked, self._stop)
        for button in (self.original_button, self.processed_button, self.stop_button):
            playback.addWidget(button)
        playback.addStretch()
        layout.addLayout(playback)

        self.original_level = QLabel("原始音频 LUFS · 待抽样")
        layout.addWidget(self.original_level)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        qconnect(self.deck_choice.currentTextChanged, self._change_deck)
        qconnect(self.field_choice.currentTextChanged, lambda _field: self._clear_samples())
        qconnect(self.sample_list.currentRowChanged, lambda _row: self._change_sample())
        self._update_buttons()

    def _sample_panel(self) -> QWidget:
        panel = QGroupBox("抽样")
        layout = QVBoxLayout(panel)
        form = QFormLayout()
        layout.addLayout(form)

        self.deck_choice = QComboBox()
        self.deck_choice.setPlaceholderText("选择牌组")
        self.deck_choice.addItems(self.settings._deck_names)
        self.deck_choice.setCurrentIndex(-1)
        self.field_choice = QComboBox()
        self.field_choice.setPlaceholderText("选择一个字段")
        for name, combo in (("抽样牌组", self.deck_choice), ("抽样字段", self.field_choice)):
            combo.setAccessibleName(name)
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(10)
            form.addRow(name, combo)

        sample_row = QHBoxLayout()
        self.sample_count = QSpinBox()
        self.sample_count.setAccessibleName("抽样数量")
        self.sample_count.setRange(1, 30)
        self.sample_count.setValue(3)
        sample_row.addWidget(self.sample_count)
        self.sample_button = QPushButton("随机抽样")
        self.sample_button.setAutoDefault(False)
        qconnect(self.sample_button.clicked, self._pick_samples)
        sample_row.addWidget(self.sample_button)
        sample_row.addStretch()
        form.addRow("抽样数量", sample_row)

        self.results_label = QLabel("样本")
        layout.addWidget(self.results_label)
        self.sample_list = QListWidget()
        self.sample_list.setAccessibleName("试听样本")
        layout.addWidget(self.sample_list, 1)
        self.sample_label = QLabel("尚未抽样" if self._collection is not None else "请先打开 Anki 集合。")
        self.sample_label.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.sample_label)
        return panel

    def _parameter_panel(self) -> QWidget:
        panel = QGroupBox("试听参数")
        layout = QVBoxLayout(panel)
        form = QFormLayout()
        layout.addLayout(form)
        self.lufs_edit = QLineEdit()
        self.lufs_edit.setPlaceholderText("例如 -18")
        add_parameter_row(form, "目标响度（LUFS）", self.lufs_edit, *LUFS_HELP)
        self.true_peak_spin, self.lra_spin, self.dual_mono = add_advanced_loudness_rows(form)
        settings = self.settings
        for control, main in ((self.true_peak_spin, settings.true_peak_spin), (self.lra_spin, settings.lra_spin)):
            qconnect(main.valueChanged, control.setValue)
            qconnect(control.valueChanged, main.setValue)
            qconnect(control.valueChanged, lambda _value: self.refresh_result())
        qconnect(settings.dual_mono.toggled, self.dual_mono.setChecked)
        qconnect(self.dual_mono.toggled, settings.dual_mono.setChecked)
        qconnect(self.dual_mono.toggled, lambda _checked: self.refresh_result())
        qconnect(self.dual_mono.toggled, lambda _checked: self._update_original_level())
        qconnect(settings.lufs_edit.textChanged, self.lufs_edit.setText)
        qconnect(self.lufs_edit.textChanged, settings.lufs_edit.setText)
        qconnect(self.lufs_edit.textChanged, lambda _text: self.refresh_result())
        layout.addStretch()
        return panel

    def _current_rules(self) -> dict:
        try:
            return self.settings._read_deck_rules()
        except ValueError:
            return self.settings._config["deck_rules"]

    def _change_deck(self, deck: str) -> None:
        rule = rule_for_deck(deck, self._current_rules()) or {}
        preferred = rule.get("field_names", [])
        with QSignalBlocker(self.field_choice):
            self.field_choice.clear()
            if deck:
                self.field_choice.addItems(list(dict.fromkeys([*preferred, *self.settings._field_names])))
                self.field_choice.setCurrentIndex(0 if preferred else -1)
        self._clear_samples()

    def _reference_field(self) -> str:
        rule = rule_for_deck(self.deck_choice.currentText(), self._current_rules())
        if rule and self.field_choice.currentText() in rule["field_names"]:
            return rule.get("reference_field", "")
        return ""

    def _selected_sample(self) -> PreviewSample | None:
        row = self.sample_list.currentRow()
        return self._samples[row] if 0 <= row < len(self._samples) else None

    def _change_sample(self) -> None:
        self._stop()
        sample = self._selected_sample()
        self.status.clear()
        if sample is not None:
            self.sample_label.setText("来源 · 原始备份" if sample.from_backup else "来源 · 当前媒体文件")
            self.refresh_result()
        else:
            self.sample_label.setText("尚未抽样" if self._collection is not None else "请先打开 Anki 集合。")
        self._update_buttons()
        self._update_original_level()

    def _update_buttons(self) -> None:
        available = self._collection is not None and self._collection is mw.col and not self._busy
        self.deck_choice.setEnabled(available)
        self.field_choice.setEnabled(available and bool(self.deck_choice.currentText()))
        self.sample_count.setEnabled(available)
        self.sample_button.setEnabled(available and bool(self.deck_choice.currentText() and self.field_choice.currentText()))
        self.sample_list.setEnabled(available)
        has_sample = self._selected_sample() is not None
        for button in (self.original_button, self.processed_button):
            button.setEnabled(available and has_sample)
        self.stop_button.setEnabled(has_sample)

    def _run_preview_task(self, task, success, message: str | None, *, uses_collection: bool) -> None:
        self._busy = True
        self._update_buttons()
        if message is not None:
            self.status.setText(message)

        def finished(future):
            self._busy = False
            if self._closed:
                self._clean_temp()
                return
            self._update_buttons()
            if self._collection is not mw.col:
                self.status.setText("Anki 集合已切换，请重新打开设置。")
                return
            try:
                success(future.result())
            except Exception as exc:
                self.status.setText(f"试听失败\n{exc}")
            else:
                self._update_original_level()

        mw.taskman.run_in_background(task, finished, uses_collection=uses_collection)

    @staticmethod
    def _temporary_file(directory: str, suffix: str) -> Path:
        with tempfile.NamedTemporaryFile(dir=directory, suffix=suffix, delete=False) as temporary:
            return Path(temporary.name)

    @staticmethod
    def _discard(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            # The player can keep a preview file open until playback stops.
            pass

    def _clear_samples(self) -> None:
        self.sample_list.setCurrentRow(-1)
        for sample in self._samples:
            self._discard(sample.snapshot)
        for result in self._rendered.values():
            self._discard(result.path)
        self._samples.clear()
        self._rendered.clear()
        self._original_levels.clear()
        self.sample_list.clear()
        self.results_label.setText("样本")
        self.status.clear()
        self._update_buttons()

    def _pick_samples(self) -> None:
        try:
            if self._temp is None:
                self._temp = tempfile.TemporaryDirectory(prefix="sentenceaudio-preview-", ignore_cleanup_errors=True)
        except OSError as exc:
            self.status.setText(str(exc))
            return

        self._stop()
        deck = self.deck_choice.currentText()
        field = self.field_choice.currentText()
        reference_field = self._reference_field()
        count = self.sample_count.value()
        previous = {sample.name for sample in self._samples}
        directory = self._temp.name
        col = self._collection
        store = self.settings.backups.store

        def task():
            samples = []
            try:
                for media, references in pick_audio_samples(col, deck, field, reference_field, count, previous):
                    backup = store.original(media.name)
                    snapshot = self._temporary_file(directory, media.suffix)
                    samples.append(PreviewSample(media.name, snapshot, backup is not None, references))
                    shutil.copyfile(backup or media, snapshot)
            except OSError:
                for sample in samples:
                    self._discard(sample.snapshot)
                raise
            return samples

        def success(result):
            self._clear_samples()
            self.results_label.setText(f"样本（{len(result)} / {count}）")
            if result:
                self._samples = result
                self._sample_reference_field = reference_field
                self.sample_list.addItems([sample.name for sample in result])
                self.sample_list.setCurrentRow(0)
            else:
                self.status.setText("在所选牌组和字段中没有找到可试听的音频。")
            self._update_buttons()

        self._run_preview_task(task, success, "正在随机抽样…", uses_collection=True)

    def _play_original(self) -> None:
        sample = self._selected_sample()
        if sample is not None:
            self._play(sample.snapshot)

    def _play_processed(self) -> None:
        sample = self._selected_sample()
        if sample is None or self._busy:
            return
        if self._reference_field() != self._sample_reference_field:
            self._clear_samples()
            self.status.setText("参考音频字段已调整，请重新抽样。")
            return
        try:
            config = self.settings._audio_settings()
            ffmpeg = resolve_ffmpeg(config["ffmpeg_path"])
            if not ffmpeg:
                raise ValueError("找不到 FFmpeg。请前往高级设置检查路径。")
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        source = sample.snapshot
        settings = dict(config, references={path: reference_stamp(path) for path in sample.references})
        rendered = self._rendered.get(source)
        if rendered is not None and settings == rendered.settings:
            self.refresh_result(play=True)
            return

        self._stop()

        def task():
            output = self._temporary_file(str(source.parent), source.suffix)
            try:
                reference = reference_loudness(probe_loudness(ffmpeg, path, config) for path in sample.references)
                target = config["target_lufs"] if reference is None else reference
                actual = normalize_audio(ffmpeg, source, output, dict(config, target_lufs=target))
                return PreviewResult(settings, output, actual, target, reference is not None)
            except Exception:
                self._discard(output)
                raise

        def success(result):
            if rendered is not None:
                self._discard(rendered.path)
            self._rendered[source] = result
            self.refresh_result(play=True)

        self._run_preview_task(task, success, "正在生成试听…", uses_collection=False)

    def refresh_result(self, *, play: bool = False) -> None:
        sample = self._selected_sample()
        if self._busy or sample is None:
            return
        rendered = self._rendered.get(sample.snapshot)
        if rendered is None:
            return
        try:
            current = dict(
                self.settings._audio_settings(), references={path: reference_stamp(path) for path in sample.references}
            )
        except ValueError:
            current = None
        if current != rendered.settings:
            self.status.setText("参数已调整。点击「播放处理后音频」生成新的试听。")
            return
        target_source = "参考" if rendered.from_reference else "固定目标"
        self.status.setText(f"处理后 {rendered.actual:.1f} LUFS（{target_source} {rendered.target:.1f} LUFS）")
        if play and self.isVisible():
            self._play(rendered.path)

    def _update_original_level(self) -> None:
        sample = self._selected_sample()
        if sample is None:
            self.original_level.setText("原始音频 LUFS · 待抽样")
            return
        if self._busy or self._closed or not self.isVisible():
            return
        ffmpeg = resolve_ffmpeg(self.settings.ffmpeg_edit.text())
        if not ffmpeg:
            self.original_level.setText("原始音频 LUFS · 未找到 FFmpeg")
            return
        dual_mono = self.dual_mono.isChecked()
        key = sample.snapshot, ffmpeg, dual_mono
        if key in self._original_levels:
            level = self._original_levels[key]
            text = f"{level:.1f} LUFS" if level is not None else "无法测量"
            self.original_level.setText(f"原始音频 · {text}")
            return

        self.original_level.setText("原始音频 LUFS · 正在测量…")
        # The input measurement is independent of the normalization target.
        config = {"target_lufs": -18.0, "true_peak": -1.5, "target_lra": 7.0, "dual_mono": dual_mono}

        def success(level):
            self._original_levels[key] = level

        self._run_preview_task(lambda: probe_loudness(ffmpeg, sample.snapshot, config), success, None, uses_collection=False)

    def _play(self, path: Path) -> None:
        try:
            av_player.stop_and_clear_queue()
            play_with_caller = getattr(av_player, "play_file_with_caller", None)
            if play_with_caller is not None:
                play_with_caller(str(path), self)
            else:
                av_player.play_file(str(path))
                self._legacy_playing = True
        except Exception as exc:
            self.status.setText(f"播放失败\n{exc}")

    def _stop(self) -> None:
        try:
            stop_for_caller = getattr(av_player, "stop_and_clear_queue_if_caller", None)
            if stop_for_caller is not None:
                stop_for_caller(self)
            elif self._legacy_playing:
                av_player.stop_and_clear_queue()
                self._legacy_playing = False
        except Exception as exc:
            if not self._closed:
                self.status.setText(f"停止试听失败\n{exc}")

    def select_default_deck(self) -> None:
        if not self.deck_choice.currentText():
            for name in self._current_rules():
                if self.deck_choice.findText(name) >= 0:
                    self.deck_choice.setCurrentText(name)
                    break

    def tab_changed(self) -> None:
        if self.isVisible():
            self.select_default_deck()
            if self._samples and not self._busy and self._reference_field() != self._sample_reference_field:
                self._clear_samples()
                self.status.setText("参考音频字段已调整，请重新抽样。")
            else:
                self.refresh_result()
                self._update_original_level()
        else:
            self._stop()

    def finish(self) -> None:
        self._closed = True
        self._stop()
        if not self._busy:
            self._clean_temp()

    def _clean_temp(self) -> None:
        if self._temp is not None:
            QTimer.singleShot(250, self._temp.cleanup)
            self._temp = None


class BackupPage(QWidget):
    def __init__(self, settings: SettingsDialog):
        super().__init__(settings)
        self.settings = settings
        self._collection = mw.col
        self.store = backup_store_for(self._collection) if self._collection is not None else None
        self._closed = False
        self._restoring = False
        self._overview_request = 0

        layout = QVBoxLayout(self)
        overview = QGroupBox("备份概览")
        summary = QVBoxLayout(overview)
        metrics = QHBoxLayout()
        summary.addLayout(metrics)
        self.count, self.size, self.enabled_status = (
            self._add_metric(metrics, title) for title in ("已备份音频", "占用空间", "备份状态")
        )
        actions = QHBoxLayout()
        self.enabled = QCheckBox("保留原始音频备份")
        qconnect(self.enabled.toggled, lambda enabled: self.enabled_status.setText("已启用" if enabled else "已关闭"))
        actions.addWidget(self.enabled)
        actions.addWidget(information_button(
            "原始音频备份", "备份保留第一次标准化前的原始音频，可用于试听、还原或重新处理。", self,
        ))
        actions.addStretch()
        self.open_folder = QPushButton("打开目录")
        self.open_profile_backups = QPushButton("打开 Profile 备份目录")
        self.link_legacy = QPushButton("关联旧版备份")
        qconnect(self.open_folder.clicked, lambda: self._open_directory(self.store.backup_dir))
        qconnect(self.open_profile_backups.clicked, lambda: self._open_directory(self.store.profile_backup_dir))
        qconnect(self.link_legacy.clicked, self._associate_legacy)
        for button in (self.open_folder, self.open_profile_backups, self.link_legacy):
            button.setAutoDefault(False)
            button.setEnabled(self.store is not None)
            actions.addWidget(button)
        self.open_profile_backups.hide()
        self.link_legacy.hide()
        summary.addLayout(actions)
        layout.addWidget(overview)

        restore = QGroupBox("还原原始音频")
        self.restore_options = QVBoxLayout(restore)
        hint = QLabel("还原锁定 · 自动标准化会跳过已还原的文件。手动批处理仍可重新标准化。")
        hint.setWordWrap(True)
        self.restore_options.addWidget(hint)
        self.selected_scope = QRadioButton("指定牌组和字段")
        self.configured_scope = QRadioButton("所有已配置的牌组和字段")
        self.profile_scope = QRadioButton("当前 Profile 的所有备份")
        for option in (self.selected_scope, self.configured_scope, self.profile_scope):
            self.restore_options.addWidget(option)
        self.selected_scope.setChecked(True)

        self.scope_fields = QWidget()
        scope_layout = QVBoxLayout(self.scope_fields)
        scope_layout.setContentsMargins(0, 0, 0, 0)
        selectors = QHBoxLayout()
        scope_layout.addLayout(selectors)
        self.deck_choice = QComboBox()
        self.deck_choice.setPlaceholderText("选择牌组")
        self.deck_choice.addItems(settings._deck_names)
        self.deck_choice.setCurrentIndex(-1)
        self.field_choice = QComboBox()
        self.field_choice.setPlaceholderText("选择字段")
        self.field_choice.addItems(settings._field_names)
        self.field_choice.setCurrentIndex(-1)
        for title, combo in (("目标牌组", self.deck_choice), ("音频字段", self.field_choice)):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(12)
            column = QVBoxLayout()
            label = QLabel(title)
            label.setBuddy(combo)
            column.addWidget(label)
            column.addWidget(combo)
            selectors.addLayout(column, 1)
        self.include_subdecks = QCheckBox("包含子牌组")
        scope_layout.addWidget(self.include_subdecks)
        qconnect(self.selected_scope.toggled, self.scope_fields.setEnabled)
        self.restore_options.addWidget(self.scope_fields)

        self.restore_button = QPushButton("还原原始音频…")
        self.restore_button.setAutoDefault(False)
        self.restore_button.setEnabled(self.store is not None)
        qconnect(self.restore_button.clicked, self._start_restore)
        self.restore_options.addWidget(self.restore_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.restore_options.addWidget(self.status)
        layout.addWidget(restore)
        layout.addStretch()

    @staticmethod
    def _add_metric(row: QHBoxLayout, title: str) -> QLabel:
        column = QVBoxLayout()
        column.setSpacing(4)
        column.addWidget(QLabel(title))
        value = QLabel("—")
        font = value.font()
        font.setBold(True)
        value.setFont(font)
        column.addWidget(value)
        row.addLayout(column, 1)
        return value

    def select_default_scope(self) -> None:
        for deck, rule in self.settings._config["deck_rules"].items():
            if self.deck_choice.findText(deck) >= 0 and rule["field_names"]:
                self.deck_choice.setCurrentText(deck)
                self.field_choice.setCurrentText(rule["field_names"][0])
                self.include_subdecks.setChecked(rule["include_subdecks"])
                break

    def refresh(self) -> None:
        if self.store is None or self._closed:
            return
        self._overview_request += 1
        request = self._overview_request
        store = self.store
        self.enabled_status.setText("已启用" if self.enabled.isChecked() else "已关闭")

        def task():
            files = store.inventory()
            size = sum(path.stat().st_size for path in files.values())
            extra_directory = store.owns_legacy() and store.profile_backup_dir.is_dir()
            return len(files), size, extra_directory, store.has_unassigned_legacy()

        def finished(future):
            if self._closed or request != self._overview_request:
                return
            try:
                count, size, extra_directory, unassigned = future.result()
            except OSError as exc:
                self.status.setText(f"无法读取备份概览\n{exc}")
                return
            self.count.setText(f"{count:,} 个文件")
            if size >= 1_000_000_000:
                self.size.setText(f"{size / 1_000_000_000:.2f} GB")
            elif size >= 1_000_000:
                self.size.setText(f"{size / 1_000_000:.2f} MB")
            elif size >= 1_000:
                self.size.setText(f"{size / 1_000:.1f} KB")
            else:
                self.size.setText(f"{size} B")
            self.open_profile_backups.setVisible(extra_directory)
            self.link_legacy.setVisible(unassigned)

        mw.taskman.run_in_background(task, finished, uses_collection=False)

    def _open_directory(self, directory: Path) -> None:
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            showWarning(str(exc), parent=self)
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory)))

    def _associate_legacy(self) -> None:
        profile = getattr(mw.pm, "name", None) or "当前 Profile"
        if not askUser(
            f"旧版备份没有记录所属 Profile。确认这些备份来自「{profile}」后再关联。",
            parent=self, defaultno=True, title="关联旧版备份",
        ):
            return
        try:
            if not self.store.associate_legacy():
                raise OSError("旧版备份已关联到其他 Profile。")
        except OSError as exc:
            showWarning(str(exc), parent=self)
            return
        self.refresh()

    def _start_restore(self) -> None:
        store, col = self.store, self._collection
        if store is None or col is not mw.col or self._restoring:
            return
        if self.selected_scope.isChecked():
            deck, field = self.deck_choice.currentText(), self.field_choice.currentText()
            if not (deck and field):
                self.status.setText("请选择要还原的牌组和字段。")
                return
            rules = {deck: {"field_names": [field], "include_subdecks": self.include_subdecks.isChecked()}}
            scope = f"{deck} / {field}"
        elif self.configured_scope.isChecked():
            try:
                rules = self.settings._read_deck_rules()
            except ValueError as exc:
                self.status.setText(str(exc))
                return
            scope = self.configured_scope.text()
        else:
            rules = None
            scope = self.profile_scope.text()

        self._restoring = True
        self.restore_button.setEnabled(False)
        self.status.setText("正在查找可还原的音频…")

        def find():
            inventory = store.inventory()
            if rules is None:
                return set(inventory)
            filenames = collect_existing_audio(col, {"deck_rules": rules})["files"]
            names = {os.path.normcase(name): name for name in inventory}
            return {names[key] for filename in filenames if (key := os.path.normcase(filename)) in names}

        def found(future):
            if self._closed:
                return
            if col is not mw.col:
                self._restore_finished("Anki 集合已切换，请重新打开设置。")
                return
            try:
                files = future.result()
            except Exception as exc:
                self._restore_finished(f"无法查找可还原的音频\n{exc}")
                return
            if not files:
                self._restore_finished("这个范围没有可还原的备份。")
                return
            if not askUser(
                f"在「{scope}」中找到 {len(files)} 个备份。还原会将原始音频写回当前 Profile，"
                "并锁定这些音频的自动标准化。\n\n开始还原？",
                parent=self, defaultno=True, title="还原原始音频",
            ):
                self._restore_finished("已取消还原。")
                return
            self.status.setText("正在还原原始音频…")
            mw.taskman.run_in_background(lambda: store.restore(files), finished, uses_collection=False)

        def finished(future):
            try:
                restored, errors = future.result()
                message = f"已还原并锁定 {restored} 个音频文件。"
                if errors:
                    message += f"\n{len(errors)} 个文件还原失败。\n" + "\n".join(errors[:5])
            except Exception as exc:
                message = f"还原失败\n{exc}"
            if not self._closed:
                self._restore_finished(message.splitlines()[0])
                self.refresh()
            if col is mw.col:
                showInfo(message, parent=mw)

        # Restoration shares the collection executor with normalization so file writes are serialized.
        mw.taskman.run_in_background(find, found)

    def _restore_finished(self, message: str) -> None:
        self._restoring = False
        self.restore_button.setEnabled(self._collection is mw.col)
        self.status.setText(message)

    def finish(self) -> None:
        self._closed = True


class SettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent or mw)
        self.setWindowTitle("SentenceAudio Loudness Normalizer")
        self.setMinimumWidth(700)
        self.resize(840, 540)
        self._config = get_config()
        self._deck_names = all_deck_names()
        self._field_names = all_field_names()
        self._build_ui()
        self._load_values()
        self.preview.select_default_deck()
        self.backups.select_default_scope()
        self._update_ffmpeg_status()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        self.tabs = QTabWidget()
        outer.addWidget(self.tabs, 1)
        self.tabs.addTab(self._general_page(), "常规设置")
        advanced = self._advanced_page()
        self.preview = AudioPreview(self)
        self.tabs.addTab(self.preview, "音频试听")
        self.tabs.addTab(advanced, "高级设置")
        self.backups = BackupPage(self)
        self.tabs.addTab(self.backups, "备份设置")
        qconnect(self.tabs.currentChanged, lambda _index: self._tab_changed())
        qconnect(self.finished, lambda _result: self.preview.finish())
        qconnect(self.finished, lambda _result: self.backups.finish())

        buttons = QHBoxLayout()
        buttons.addStretch()
        self.save_button = QPushButton("保存设置")
        self.save_reprocess_button = QPushButton("保存设置并处理现有音频")
        self.apply_button = QPushButton("应用设置")
        self.cancel_button = QPushButton("取消")
        for button in (self.save_button, self.save_reprocess_button, self.apply_button, self.cancel_button):
            button.setAutoDefault(button is self.save_button)
            buttons.addWidget(button)
        self.save_button.setDefault(True)
        self.apply_button.setToolTip("保存当前设置并继续编辑。")
        self.save_reprocess_button.setToolTip("保存设置并扫描现有音频，确认后开始处理。")
        qconnect(self.save_button.clicked, self._save_only)
        qconnect(self.apply_button.clicked, self._save_config)
        qconnect(self.save_reprocess_button.clicked, self._save_and_process)
        qconnect(self.cancel_button.clicked, self.reject)
        outer.addLayout(buttons)

    def _tab_changed(self) -> None:
        self.preview.tab_changed()
        if self.tabs.currentWidget() is self.backups:
            self.backups.refresh()

    def _general_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        intro = QLabel("每个牌组可选择多个目标字段。单独配置的子牌组优先使用自己的设置。")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.rules_table = QTableWidget(0, 5)
        self.rules_table.setHorizontalHeaderLabels(["目标牌组", "目标音频字段", "参考音频字段（选填）", "包含子牌组", ""])
        self.rules_table.verticalHeader().hide()
        self.rules_table.verticalHeader().setDefaultSectionSize(34)
        self.rules_table.setMinimumHeight(170)
        header = self.rules_table.horizontalHeader()
        for column in (0, 1, 2):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)
        for column in (3, 4):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.rules_table, 1)

        add_deck = QPushButton("添加牌组")
        qconnect(add_deck.clicked, lambda: self._add_deck_row())
        layout.addWidget(add_deck, alignment=Qt.AlignmentFlag.AlignLeft)

        form = QFormLayout()
        layout.addLayout(form)

        self.lufs_edit = QLineEdit()
        self.lufs_edit.setPlaceholderText("例如 -18")
        add_parameter_row(form, "目标响度（LUFS）", self.lufs_edit, *LUFS_HELP)

        self.auto_process = QCheckBox("新增或更新笔记音频时自动处理")
        form.addRow(self.auto_process)
        return page

    def _advanced_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        layout.addLayout(form)

        self.true_peak_spin, self.lra_spin, self.dual_mono = add_advanced_loudness_rows(form)

        self.processing_workers = QComboBox()
        self.processing_workers.addItem("自动", 0)
        for count in range(1, MAX_WORKERS + 1):
            self.processing_workers.addItem(str(count), count)
        add_parameter_row(
            form, "并行处理数", self.processing_workers,
            "控制同时处理的音频文件数量。",
            "自动模式根据 CPU 选择最多 4 路并行。复习时可以调低并行数，给其他任务留更多资源。",
        )

        ffmpeg_host = QWidget()
        ffmpeg_row = QHBoxLayout(ffmpeg_host)
        ffmpeg_row.setContentsMargins(0, 0, 0, 0)
        self.ffmpeg_edit = QLineEdit()
        self.ffmpeg_edit.setAccessibleName("FFmpeg 路径")
        self.ffmpeg_edit.setPlaceholderText("自动查找 FFmpeg")
        self.ffmpeg_browse = QPushButton("浏览…")
        qconnect(self.ffmpeg_browse.clicked, self._browse_ffmpeg)
        ffmpeg_row.addWidget(self.ffmpeg_edit, 1)
        ffmpeg_row.addWidget(self.ffmpeg_browse)
        add_parameter_row(
            form, "FFmpeg 路径", ffmpeg_host,
            "FFmpeg 负责处理音频。留空时自动查找。",
            "先查找 PATH 中的 FFmpeg。macOS 还会检查 Homebrew 和 MacPorts 的常用目录。",
        )

        self.ffmpeg_status = HintLabel()
        self.ffmpeg_status.setTextFormat(Qt.TextFormat.PlainText)
        form.addRow("", self.ffmpeg_status)
        qconnect(self.ffmpeg_edit.textChanged, lambda _text: self._update_ffmpeg_status())

        layout.addStretch()
        return page

    def _add_deck_row(self, deck: str = "", rule: dict | None = None) -> None:
        rule = rule or {}
        row = self.rules_table.rowCount()
        self.rules_table.insertRow(row)
        combo = QComboBox()
        combo.setEditable(True)
        combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        combo.addItem("")
        combo.addItems(self._deck_names)
        combo.setCurrentText(deck)
        combo.lineEdit().setPlaceholderText("选择牌组")
        combo.setAccessibleName("目标牌组")
        self.rules_table.setCellWidget(row, 0, combo)

        fields = QPushButton()
        fields.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        fields.setAccessibleName("选择目标音频字段")
        self._set_fields(fields, rule.get("field_names", []))
        qconnect(fields.clicked, lambda: self._choose_fields(fields))
        self.rules_table.setCellWidget(row, 1, fields)

        reference = QComboBox()
        reference.setAccessibleName("参考音频字段")
        reference.setToolTip("选择同一笔记中用于测量目标响度的音频字段。")
        reference.addItem("使用目标响度", "")
        reference_field = rule.get("reference_field", "")
        names = dict.fromkeys([*self._field_names, reference_field])
        for field in names:
            if field:
                reference.addItem(field, field)
        reference.setCurrentIndex(reference.findData(reference_field))
        self.rules_table.setCellWidget(row, 2, reference)

        subdecks = QTableWidgetItem()
        subdecks.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable)
        subdecks.setCheckState(Qt.CheckState.Checked if rule.get("include_subdecks") else Qt.CheckState.Unchecked)
        self.rules_table.setItem(row, 3, subdecks)

        remove = QPushButton("移除")
        qconnect(remove.clicked, lambda: self.rules_table.removeRow(self.rules_table.row(subdecks)))
        self.rules_table.setCellWidget(row, 4, remove)

    @staticmethod
    def _set_fields(button: QPushButton, field_names: list[str]) -> None:
        summary = "、".join(field_names)
        button.setProperty("field_names", field_names)
        button.setText(summary.replace("&", "&&") or "选择字段…")
        button.setToolTip(summary)
        button.setAccessibleDescription(summary)

    def _choose_fields(self, button: QPushButton) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("选择目标音频字段")
        dialog.resize(380, 340)
        layout = QVBoxLayout(dialog)
        choices = QListWidget()
        choices.setAccessibleName("目标音频字段")
        selected = button.property("field_names")
        for name in dict.fromkeys([*self._field_names, *selected]):
            item = QListWidgetItem(name, choices)
            item.setCheckState(Qt.CheckState.Checked if name in selected else Qt.CheckState.Unchecked)
        layout.addWidget(choices)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("确定")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        qconnect(buttons.accepted, dialog.accept)
        qconnect(buttons.rejected, dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            items = (choices.item(index) for index in range(choices.count()))
            self._set_fields(button, [item.text() for item in items if item.checkState() == Qt.CheckState.Checked])
        dialog.deleteLater()

    def _load_values(self) -> None:
        for deck, rule in self._config["deck_rules"].items():
            self._add_deck_row(deck, rule)
        if not self.rules_table.rowCount():
            self._add_deck_row()
        if self._config["target_lufs"] is None:
            self.lufs_edit.setText("")
        else:
            self.lufs_edit.setText(str(self._config["target_lufs"]))
        self.true_peak_spin.setValue(self._config["true_peak"])
        self.lra_spin.setValue(self._config["target_lra"])
        self.dual_mono.setChecked(self._config["dual_mono"])
        self.processing_workers.setCurrentIndex(self.processing_workers.findData(self._config["processing_workers"]))
        self.auto_process.setChecked(self._config["auto_process_new_audio"])
        self.backups.enabled.setChecked(self._config["backup_originals"])
        ffmpeg_path = self._config["ffmpeg_path"]
        self.ffmpeg_edit.setText("" if ffmpeg_path == "ffmpeg" else ffmpeg_path)

    def _browse_ffmpeg(self) -> None:
        current = self.ffmpeg_edit.text().strip()
        start_dir = ""
        if current:
            path = Path(os.path.expandvars(os.path.expanduser(current)))
            if path.exists():
                start_dir = str(path.parent)
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "选择 ffmpeg 可执行文件",
            start_dir,
            "Executable (*.exe);;All files (*)" if os.name == "nt" else "All files (*)",
        )
        if filename:
            self.ffmpeg_edit.setText(filename)

    def _update_ffmpeg_status(self) -> None:
        resolved = resolve_ffmpeg(self.ffmpeg_edit.text())
        self.ffmpeg_status.setText(f"已找到 {resolved}" if resolved else "未找到 FFmpeg。可点击「浏览…」选择可执行文件。")

    def _read_deck_rules(self) -> dict:
        deck_names = {deck.casefold(): deck for deck in self._deck_names}
        rules = {}
        for row in range(self.rules_table.rowCount()):
            deck_text = self.rules_table.cellWidget(row, 0).currentText().strip()
            field_names = self.rules_table.cellWidget(row, 1).property("field_names")
            reference_field = self.rules_table.cellWidget(row, 2).currentData()
            if not (deck_text or field_names or reference_field):
                continue
            deck = deck_names.get(deck_text.casefold())
            if not deck or not field_names:
                raise ValueError(f"第 {row + 1} 行请选择有效牌组和至少一个目标音频字段。")
            if deck in rules:
                raise ValueError(f"牌组已重复添加 · {deck}")
            if reference_field in field_names:
                raise ValueError(f"第 {row + 1} 行请选择不同的目标音频字段与参考音频字段。")
            rules[deck] = {
                "field_names": field_names,
                "reference_field": reference_field,
                "include_subdecks": self.rules_table.item(row, 3).checkState() == Qt.CheckState.Checked,
            }
        if not rules:
            raise ValueError("请在常规设置中选择至少一个牌组和它的目标音频字段。")
        return rules

    def _audio_settings(self) -> dict:
        try:
            target_lufs = float(self.lufs_edit.text().strip())
        except ValueError:
            raise ValueError("请输入 -70 到 -5 之间的目标响度（LUFS）。") from None
        if not -70.0 <= target_lufs <= -5.0:
            raise ValueError("请输入 -70 到 -5 之间的目标响度（LUFS）。")
        return {
            "target_lufs": target_lufs,
            "true_peak": float(self.true_peak_spin.value()),
            "target_lra": float(self.lra_spin.value()),
            "dual_mono": self.dual_mono.isChecked(),
            "ffmpeg_path": self.ffmpeg_edit.text().strip() or "ffmpeg",
        }

    def _save_config(self) -> bool:
        try:
            rules = self._read_deck_rules()
            audio_settings = self._audio_settings()
        except ValueError as exc:
            self.tabs.setCurrentIndex(0)
            showWarning(str(exc), parent=self)
            return False
        config = {
            **self._config,
            **audio_settings,
            "deck_rules": rules,
            "auto_process_new_audio": self.auto_process.isChecked(),
            "backup_originals": self.backups.enabled.isChecked(),
            "processing_workers": self.processing_workers.currentData(),
        }
        write_config(config)
        self._config = config
        tooltip(f'已保存 {len(config["deck_rules"])} 个牌组的设置。', period=2500)
        return True

    def _save_only(self) -> None:
        if self._save_config():
            self.accept()

    def _save_and_process(self) -> None:
        if self._save_config():
            self.accept()
            QTimer.singleShot(0, process_existing_now)


def open_settings_dialog() -> None:
    global _settings_dialog
    dialog = SettingsDialog(mw)
    _settings_dialog = dialog
    try:
        dialog.exec()
    finally:
        _settings_dialog = None
        dialog.deleteLater()


def show_status() -> None:
    config = get_config()
    ffmpeg = resolve_ffmpeg(config["ffmpeg_path"])
    media_dir = mw.col.media.dir() if mw.col is not None else "（未打开集合）"
    backup_dir = backup_store_for(mw.col).backup_dir if mw.col is not None else "（未打开集合）"

    deck_rows = []
    for deck, rule in config["deck_rules"].items():
        name = deck or "未选择牌组"
        if rule["include_subdecks"]:
            name += "（含子牌组）"
        fields = "、".join(rule["field_names"]) or "未选择目标音频字段"
        if rule["reference_field"]:
            fields += f'（参考 {rule["reference_field"]}）'
        deck_rows.append(f"{name}：{fields}")
    lufs_text = (
        f'{config["target_lufs"]:.1f} LUFS'
        if config["target_lufs"] is not None
        else "未设置"
    )

    showInfo(
        "SentenceAudio Loudness Normalizer\n\n"
        + ("\n".join(deck_rows) or "未设置目标牌组")
        + f'\n\n备用响度：{lufs_text}\n'
        f'True Peak：{config["true_peak"]:.1f} dBTP\n'
        f'自动处理新音频：{"开启" if config["auto_process_new_audio"] else "关闭"}\n'
        f'FFmpeg：{ffmpeg or "未找到"}\n\n'
        f'媒体目录：{media_dir}\n'
        f'原始音频备份：{backup_dir}'
    )


def setup_menu() -> None:
    menu = QMenu("SentenceAudio 响度", mw)
    mw.form.menuTools.addMenu(menu)

    settings_action = QAction("设置…", mw)
    qconnect(settings_action.triggered, open_settings_dialog)
    menu.addAction(settings_action)

    process_action = QAction("批量处理现有音频…", mw)
    qconnect(process_action.triggered, process_existing_now)
    menu.addAction(process_action)

    progress_action = QAction("查看处理进度", mw)
    qconnect(progress_action.triggered, show_processing_progress)
    menu.addAction(progress_action)

    menu.addSeparator()

    status_action = QAction("查看当前状态", mw)
    qconnect(status_action.triggered, show_status)
    menu.addAction(status_action)


hooks.note_will_be_added.append(on_note_will_be_added)
hooks.note_will_flush.append(on_note_will_flush)
gui_hooks.profile_will_close.append(stop_processing_on_close)
temporary_close_hook = getattr(gui_hooks, "collection_will_temporarily_close", None)
if temporary_close_hook is not None:
    temporary_close_hook.append(stop_processing_on_close)
mw.addonManager.setConfigAction(__name__, open_settings_dialog)
setup_menu()
