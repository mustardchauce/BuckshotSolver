extends RefCounted
# Native Godot controls: the same interaction model as the reference overlay.
var host
var tabs: TabContainer
var settings_path: String
var initial_size := Vector2(560, 600)
var desired_size := Vector2(560, 600)
var dragging := false
var resizing := false
var pointer_start := Vector2.ZERO
var position_start := Vector2.ZERO
var size_start := Vector2.ZERO
var memory_label: Label
var status_label: Label
var progress_label: Label
var steps: VBoxContainer
var release_button: Button
var turn_button: Button
var full_auto: CheckButton
var collapsed := false
var collapse_button: Button
var compact_summary: Label
var compact_controls: HBoxContainer
var compact_auto: Button
var expanded_nodes: Array = []
var panel_style: StyleBoxFlat
var memory_bar: ProgressBar
var system_bar: ProgressBar
var budget_toggle: CheckButton
var continuation_toggle: CheckButton
const EXTENDED_NODES := 40000000
var header_title: Label
var settings := {"language":"zh","seconds":9.0,"max_nodes":40000000,"max_depth":30,"reserve_weight":1.0,"use_continuation":true,"action_delay":0.8,"ui_scale":1.0,"auto_calculate":true,"keep_cursor_visible":true,"opacity":0.9,"extended_budget":true,"stall_seconds":0.0,"collapsed":false}

var english: Dictionary = {}
var language_picker: OptionButton
var displayed_plan: Dictionary = {}
var progress_data: Array = []

# Keep translations local to the overlay. The game's own locale is independent.
func t(source: String) -> String:
	return str(english.get(source, source)) if settings.language == "en" else source

func message(node, source: String, values: Array = [], property := "text"):
	var template = [source, values, ""]
	node.set_meta("solver_" + property, template)
	_render(node, property, template)

func prepend_notice(node, source: String):
	var template = node.get_meta("solver_text")
	template[2] = source
	_render(node, "text", template)

func _render(node, property: String, template: Array):
	var values = []
	for value in template[1]:
		if value is Dictionary and value.has("type"): values.append(action_label(value))
		elif value is String: values.append(t(value))
		else: values.append(value)
	var line = t(template[0])
	if not values.is_empty(): line = line % values
	node.set(property, t(template[2]) + line)

func _refresh_text(node):
	for property in ["text", "tooltip_text"]:
		var key = "solver_" + property
		if node.has_meta(key): _render(node, property, node.get_meta(key))
	for child in node.get_children(): _refresh_text(child)

func _update_titles():
	for i in range(tabs.get_tab_count()):
		tabs.set_tab_title(i, t(str(tabs.get_tab_control(i).name)))
	host.mode.set_item_text(0, t("公开信息（默认）"))

func _select_language(index: int):
	settings.language = "en" if index == 1 else "zh"
	_refresh_text(host.panel)
	_update_titles()
	if not displayed_plan.is_empty():
		var choices = steps.get_node_or_null("compare_actions")
		var selected = choices.selected if choices != null else 0
		var summary = compact_summary.get_meta("solver_text", [])
		show_plan(displayed_plan)
		if not summary.is_empty(): message(compact_summary, summary[0], summary[1])
		choices = steps.get_node_or_null("compare_actions")
		if choices != null and selected > 0 and selected < choices.item_count:
			choices.select(selected)
			choices.item_selected.emit(selected)
	if not progress_data.is_empty(): show_search_progress.callv(progress_data)
	clamp_panel()
	save()

func has_open_menu() -> bool:
	var choices = steps.get_node_or_null("compare_actions")
	return language_picker.get_popup().visible or (choices != null and choices.get_popup().visible)

func build(owner):
	host = owner
	settings_path = OS.get_executable_path().get_base_dir().path_join("solver-settings.cfg")
	var path = OS.get_executable_path().get_base_dir().get_base_dir().path_join("mod/en.json")
	var translations = JSON.parse_string(FileAccess.get_file_as_string(path))
	if translations is Dictionary: english = translations
	var fallback = "zh" if OS.get_locale_language() == "zh" else "en"
	settings.language = fallback
	var config = ConfigFile.new()
	if not OS.get_cmdline_args().has("--script") and config.load(settings_path) == OK:
		for key in settings: settings[key] = config.get_value("settings", key, settings[key])
	if settings.language not in ["zh", "en"]: settings.language = fallback
	if english.is_empty(): settings.language = "zh"
	settings.seconds = clampf(float(settings.seconds), 0.05, 3600 if settings.extended_budget else 10)
	settings.max_nodes = clampi(int(settings.max_nodes), 100, EXTENDED_NODES if settings.extended_budget else 200000)
	settings.max_depth = clampi(int(settings.max_depth), 1, 100 if settings.extended_budget else 30)
	settings.stall_seconds = clampf(float(settings.stall_seconds), 0.0, 600.0)
	settings.opacity = clampf(float(settings.opacity),0.15,1.0)
	collapsed = bool(settings.collapsed)
	settings.reserve_weight = clampf(float(settings.reserve_weight), 0, 6)
	settings.action_delay = clampf(float(settings.action_delay), 0.2, 3)
	settings.ui_scale = clampf(float(settings.ui_scale), 0.65, 1.5)
	host.panel = PanelContainer.new()
	var panel = host.panel
	host.add_child(panel)
	panel.position = config.get_value("window", "position", Vector2(24, 24))
	panel.custom_minimum_size = Vector2(480, 480)
	initial_size = config.get_value("window", "size", Vector2(560, 600))
	panel.size = initial_size
	panel.scale = Vector2.ONE * float(settings.ui_scale)
	var theme = Theme.new()
	var font = SystemFont.new()
	font.font_names = PackedStringArray(["Microsoft YaHei", "Arial"])
	theme.default_font = font
	theme.default_font_size = 16
	for state in ["normal", "hover", "pressed", "disabled"]:
		var button_style = StyleBoxFlat.new()
		button_style.bg_color = Color("293442") if state == "normal" else Color("3e4e61")
		if state == "disabled": button_style.bg_color = Color("1c232c")
		button_style.set_corner_radius_all(5)
		button_style.content_margin_left = 8
		button_style.content_margin_right = 8
		theme.set_stylebox(state, "Button", button_style)
	panel.theme = theme
	var style = StyleBoxFlat.new()
	panel_style = style
	style.bg_color = Color("141a22")
	style.bg_color.a = float(settings.opacity)
	style.border_color = Color("485363")
	style.set_border_width_all(1)
	style.set_corner_radius_all(12)
	style.content_margin_left = 18
	style.content_margin_right = 18
	style.content_margin_top = 12
	style.content_margin_bottom = 10
	panel.add_theme_stylebox_override("panel", style)
	var col = VBoxContainer.new()
	col.add_theme_constant_override("separation", 6)
	panel.add_child(col)
	var header = HBoxContainer.new()
	col.add_child(header)
	var title = Label.new()
	header_title = title
	title.add_theme_color_override("font_color", Color("e6c68a"))
	title.add_theme_font_size_override("font_size", 21)
	title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	title.mouse_filter = Control.MOUSE_FILTER_STOP
	title.mouse_default_cursor_shape = Control.CURSOR_MOVE
	message(title, "拖动标题移动面板；右下角调整尺寸", [], "tooltip_text")
	title.gui_input.connect(_drag)
	header.add_child(title)
	collapse_button = button(header, "− 收起", toggle_collapsed)
	button(header, "F8 隐藏", func(): panel.hide())
	status_label = label(col, "● 建议模式 · 等待玩家回合")
	status_label.add_theme_color_override("font_color", Color("91c9b7"))
	# Live line for the running search (10/A4); hidden unless a search is in flight.
	progress_label = label(col, "")
	progress_label.add_theme_color_override("font_color", Color("e6c68a"))
	progress_label.hide()
	compact_summary = label(col, "等待建议")
	compact_summary.max_lines_visible = 2
	compact_controls = HBoxContainer.new()
	col.add_child(compact_controls)
	compact_auto = button(compact_controls, "单局自动：关", func(): host._set_execution(0 if host.execution_mode == 2 else 2))
	button(compact_controls, "停止计算 / 执行", func(): host._stop_execution("已停止"))
	var actions = HBoxContainer.new()
	expanded_nodes.append(actions)
	col.add_child(actions)
	host.apply_button = button(actions, "执行一步", host._execute)
	host.apply_button.disabled = true
	turn_button = button(actions, "执行本回合", func(): host._set_execution(1))
	button(actions, "停止", func(): host._stop_execution("已停止自动执行"))
	button(actions, "重新计算", host._recalculate)
	full_auto = CheckButton.new()
	message(full_auto, "单局自动操作")
	message(full_auto, "自动领取道具、执行建议并继续加倍，直到本局失败或按 F9 停止。", [], "tooltip_text")
	full_auto.toggled.connect(func(enabled): host._set_execution(2 if enabled else 0))
	col.add_child(full_auto)
	expanded_nodes.append(full_auto)
	tabs = TabContainer.new()
	tabs.size_flags_vertical = Control.SIZE_EXPAND_FILL
	col.add_child(tabs)
	expanded_nodes.append(tabs)
	var transparent = StyleBoxEmpty.new()
	tabs.add_theme_stylebox_override("panel", transparent)
	var overview = page("行动")
	host.info = label(overview, "等待无尽模式装弹与玩家回合……")
	host.info.add_theme_font_size_override("font_size", 14)
	host.info.add_theme_color_override("font_color", Color("afbfce"))
	overview.add_theme_constant_override("separation", 6)
	steps = VBoxContainer.new()
	steps.add_theme_constant_override("separation", 6)
	overview.add_child(steps)
	label(steps, "暂无建议。获取公开局面后开始搜索。")
	var general = page("常规")
	label(general, "Language / 语言")
	language_picker = OptionButton.new()
	language_picker.name = "language"
	language_picker.add_item("简体中文")
	language_picker.add_item("English")
	language_picker.select(1 if settings.language == "en" else 0)
	language_picker.disabled = english.is_empty()
	language_picker.item_selected.connect(_select_language)
	general.add_child(language_picker)
	label(general, "信息来源")
	host.mode = OptionButton.new()
	host.mode.add_item("公开信息（默认）")
	host.mode.item_selected.connect(host._mode_changed)
	general.add_child(host.mode)
	host.auto_button = CheckButton.new()
	message(host.auto_button, "自动计算建议")
	host.auto_button.button_pressed = bool(settings.auto_calculate)
	host.auto_button.toggled.connect(func(value): settings.auto_calculate = value; save())
	general.add_child(host.auto_button)
	var cursor_toggle = CheckButton.new()
	message(cursor_toggle, "动画中保持鼠标可见")
	message(cursor_toggle, "只保留系统鼠标供拖动求解器；游戏物件仍遵循游戏自己的交互许可，不会因此可点击。", [], "tooltip_text")
	cursor_toggle.button_pressed = bool(settings.keep_cursor_visible)
	cursor_toggle.toggled.connect(func(value): settings.keep_cursor_visible = value; save())
	general.add_child(cursor_toggle)
	continuation_toggle = CheckButton.new()
	message(continuation_toggle, "跨阶段估值（公开信息）")
	continuation_toggle.button_pressed = bool(settings.use_continuation)
	general.add_child(continuation_toggle)
	label(general, "按下次清桌前的过关机会评估双方道具。第 3 阶段继续加倍时，也考虑下一关。")
	number(general, "保留道具倾向", "reserve_weight", 0, 6, 0.25)
	label(general, "关闭跨阶段估值或缺少阶段信息时，按原评分计算。此时倾向值越高，越鼓励保留能带走的道具。")
	refresh_value_controls()
	continuation_toggle.toggled.connect(func(value):
		settings.use_continuation = value
		refresh_value_controls()
		host._invalidate_settings()
		save())
	number(general, "动作间隔（秒）", "action_delay", 0.2, 3, 0.1)
	number(general, "界面缩放", "ui_scale", 0.65, 1.5, 0.05)
	number(general, "背景不透明度", "opacity", 0.15, 1, 0.05)
	button(general, "重置面板位置和尺寸", func(): panel.position = Vector2(24,24); desired_size = Vector2(560,600); clamp_panel(); save())
	label(general, "F8 显示或隐藏面板 · F9 停止自动操作\n单局自动会继续加倍。想自己决定是否收款，请提前按 F9。")
	var performance = page("性能")
	budget_toggle = CheckButton.new()
	message(budget_toggle, "突破常规搜索限制")
	budget_toggle.button_pressed = bool(settings.extended_budget)
	performance.add_child(budget_toggle)
	number(performance, "搜索时间预算（秒）", "seconds", 0.05, 3600 if settings.extended_budget else 10, 0.05)
	number(performance, "最大搜索节点", "max_nodes", 100, EXTENDED_NODES if settings.extended_budget else 200000, 100)
	number(performance, "最大搜索深度", "max_depth", 1, 100 if settings.extended_budget else 30, 1)
	number(performance, "无改进即停（秒，推荐 10）", "stall_seconds", 0, 600, 0.5)
	budget_toggle.toggled.connect(_extended_changed)
	button(performance, "本轮精算预设（9 秒）", exact_preset)
	label(performance, "公开模式可先给出初步建议，再并行算到本轮结束或重新装弹。精算预设启用扩展预算，最多 4000 万节点、30 层。复杂局面仍可能提前停止。")
	label(performance, "扩展预算最多可设 3600 秒、4000 万节点、100 层。任一上限生效即停止。")
	label(performance, "「无改进即停」为 0 时按上面的时间预算走；大于 0 时，只要有一层没能把当前最优再提高一点，\n超过这个秒数就收工并给出当前最优——比固定时钟更早交卷，代价是可能停在还没收敛的层上。")
	label(performance, "搜索进行中面板会显示「精算中」的深度、分数与「多久没改进」，可以不等它跑完直接执行当前最优。")
	label(performance, "公开记录更新另有 4 秒预算。达到搜索上限时返回已完成深度的建议；较大预算可能增加等待和内存占用。")
	button(performance, "轻量预设", func(): preset(0.3, 10000, 10))
	button(performance, "均衡预设", func(): preset(0.8, 30000, 20))
	button(performance, "深入预设", func(): preset(3.0, 100000, 30))
	label(performance, "释放内存保留本局观察后验。搜索缓存每次请求结束即丢弃；系统可能保留可复用的内存。")
	var footer = HBoxContainer.new()
	col.add_child(footer)
	expanded_nodes.append(footer)
	memory_label = label(footer, "服务内存：读取中…")
	memory_label.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	release_button = button(footer, "释放内存", host._release_memory)
	memory_bar = memory_meter(col, "服务 / 可用")
	system_bar = memory_meter(col, "系统内存")
	var grip = label(col, "◢")
	expanded_nodes.append(grip)
	grip.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	grip.mouse_filter = Control.MOUSE_FILTER_STOP
	grip.mouse_default_cursor_shape = Control.CURSOR_FDIAGSIZE
	grip.gui_input.connect(_resize)
	host.get_viewport().size_changed.connect(clamp_panel)
	_update_titles()
	_restore_size.call_deferred()

func _restore_size():
	desired_size = initial_size
	apply_collapsed()

func toggle_collapsed():
	collapsed = not collapsed
	settings.collapsed = collapsed
	apply_collapsed()
	save()

func apply_collapsed():
	for node in expanded_nodes: node.visible = not collapsed
	progress_label.visible = not collapsed and not progress_data.is_empty()
	compact_summary.visible = collapsed
	compact_controls.visible = collapsed
	message(collapse_button, "+ 展开" if collapsed else "− 收起")
	message(header_title, "求解器 %s" if collapsed else "恶魔轮盘 / 求解器 %s", [OS.get_environment("SOLVER_RELEASE")])
	header_title.add_theme_font_size_override("font_size", 18 if collapsed else 21)
	clamp_panel()

func _extended_changed(enabled):
	settings.extended_budget = enabled
	for pair in [["seconds",3600 if enabled else 10],["max_nodes",EXTENDED_NODES if enabled else 200000],["max_depth",100 if enabled else 30]]:
		var input = tabs.find_child(pair[0],true,false)
		input.max_value = pair[1]
		settings[pair[0]] = input.value
	host._invalidate_settings()
	save()

func label(parent, text_value) -> Label:
	var node = Label.new()
	message(node, text_value)
	node.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	node.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	parent.add_child(node)
	return node

func memory_meter(parent, caption) -> ProgressBar:
	var row = HBoxContainer.new()
	parent.add_child(row)
	expanded_nodes.append(row)
	var caption_label = label(row,caption)
	caption_label.size_flags_horizontal = Control.SIZE_SHRINK_BEGIN
	caption_label.custom_minimum_size.x = 90
	caption_label.add_theme_font_size_override("font_size",13)
	var meter = ProgressBar.new()
	meter.custom_minimum_size.y = 16
	meter.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	meter.show_percentage = true
	row.add_child(meter)
	return meter

func button(parent, text_value, callback) -> Button:
	var node = Button.new()
	message(node, text_value)
	node.custom_minimum_size.y = 34
	node.pressed.connect(callback)
	parent.add_child(node)
	return node

func page(title) -> VBoxContainer:
	var scroll = ScrollContainer.new()
	scroll.name = title
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	tabs.add_child(scroll)
	var padding = MarginContainer.new()
	padding.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	padding.add_theme_constant_override("margin_right", 9)
	scroll.add_child(padding)
	var body = VBoxContainer.new()
	body.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	body.add_theme_constant_override("separation", 12)
	padding.add_child(body)
	return body

func number(parent, caption, key, minimum, maximum, step):
	var row = HBoxContainer.new()
	parent.add_child(row)
	label(row, caption)
	var input = SpinBox.new()
	input.name = key
	input.min_value = minimum
	input.max_value = maximum
	input.step = step
	input.value = float(settings[key])
	input.custom_minimum_size.x = 132
	row.add_child(input)
	input.value_changed.connect(func(value):
		settings[key] = value
		if key == "ui_scale": host.panel.scale = Vector2.ONE * value; clamp_panel()
		elif key == "opacity": panel_style.bg_color.a = value
		elif key != "action_delay": host._invalidate_settings()
		save())

func refresh_value_controls():
	continuation_toggle.disabled = host.mode.selected != 0
	tabs.find_child("reserve_weight", true, false).editable = continuation_toggle.disabled or not bool(settings.use_continuation)

func exact_preset():
	budget_toggle.button_pressed = true
	tabs.find_child("stall_seconds",true,false).value = 0.0
	preset(9.0, EXTENDED_NODES, 30)

func preset(seconds, nodes, depth):
	for pair in [["seconds",seconds],["max_nodes",nodes],["max_depth",depth]]:
		var input = tabs.find_child(pair[0], true, false)
		if input != null: input.value = pair[1]

func save():
	if OS.get_cmdline_args().has("--script"): return
	var config = ConfigFile.new()
	for key in settings: config.set_value("settings", key, settings[key])
	config.set_value("window", "position", host.panel.position)
	config.set_value("window", "size", desired_size)
	config.save(settings_path)

func _drag(event):
	if event is InputEventMouseButton and event.button_index == MOUSE_BUTTON_LEFT:
		dragging = event.pressed
		pointer_start = host.get_viewport().get_mouse_position()
		position_start = host.panel.position
		if not dragging: save()
	if event is InputEventMouseMotion and dragging:
		host.panel.position = position_start + host.get_viewport().get_mouse_position() - pointer_start
		clamp_panel()

func _resize(event):
	if event is InputEventMouseButton and event.button_index == MOUSE_BUTTON_LEFT:
		resizing = event.pressed
		pointer_start = host.get_viewport().get_mouse_position()
		size_start = host.panel.size
		if not resizing: save()
	if event is InputEventMouseMotion and resizing:
		desired_size = size_start + (host.get_viewport().get_mouse_position() - pointer_start) / host.panel.scale
		clamp_panel()

func clamp_panel():
	var viewport = host.get_viewport().get_visible_rect().size
	var space = Vector2(maxf(48,viewport.x-32),maxf(48,viewport.y-32))
	var minimum = Vector2(420,180) if collapsed else Vector2(560,480)
	var effective_scale = minf(float(settings.ui_scale), minf(space.x / minimum.x, space.y / minimum.y))
	host.panel.scale = Vector2.ONE * maxf(0.1, effective_scale)
	var available = space / host.panel.scale
	var wanted = minimum if collapsed else desired_size
	var fitted = Vector2(clampf(wanted.x,minimum.x,available.x),clampf(wanted.y,minimum.y,available.y))
	host.panel.custom_minimum_size = fitted
	host.panel.size = fitted
	var limit = viewport - host.panel.size * host.panel.scale
	host.panel.position = Vector2(clampf(host.panel.position.x,0,maxf(0,limit.x)),clampf(host.panel.position.y,0,maxf(0,limit.y)))

func chance_text(p: float) -> String:
	# Preserve the distinction between a small positive risk and zero.
	if p > 0.0 and p < 0.001: return "<0.1%"
	if p > 0.999 and p < 1.0: return ">99.9%"
	return "%.1f%%" % (100.0 * clampf(p, 0.0, 1.0))

func chance_range(low: float, high: float) -> String:
	var a = chance_text(low)
	var b = chance_text(high)
	if a == b: return a if a.begins_with("<") or a.begins_with(">") else t("约 ") + a
	return a + "–" + b

func resource_text(data: Dictionary) -> String:
	if data.is_empty(): return ""
	var lines = [t("本轮预计各自消耗 · 我方 %.2f 件 · 庄家 %.2f 件") % [data.player_spent, data.dealer_spent]]
	if data.player_stole > 0.001 or data.dealer_stole > 0.001:
		lines.append(t("另从对方取用 · 我方 %.2f 件 · 庄家 %.2f 件") % [data.player_stole, data.dealer_stole])
	var win = data.get("win", {})
	if win.get("retained", false):
		lines.append(t("若本轮过关，预计带入下关 · 我方 %.2f 件 · 庄家 %.2f 件") % [win.mine, win.theirs])
	var reload = data.get("reload", {})
	if not reload.is_empty():
		lines.append(t("若重装，补充前预计剩余 · 我方 %.2f 件 · 庄家 %.2f 件") % [reload.mine, reload.theirs])
	return "\n".join(lines)

func goal_name(kind: String) -> String:
	return {"stage":t("过本关"), "bank":t("过本关并收分"), "carry":t("连过本关和下一关")}.get(kind, "")

func raw_chance(row: Dictionary, kind: String) -> String:
	# A resource breakdown is optional. A complete search and validated goal are not.
	if goal_name(kind).is_empty() or not row.has("score"): return ""
	if typeof(row.score) not in [TYPE_INT, TYPE_FLOAT]: return ""
	var score = float(row.score)
	var probs = row.get("probabilities", {})
	if not is_finite(score) or absf(score) > 100.0: return ""
	if float(probs.get("unresolved", 0.0)) != 0.0: return ""
	var death = float(probs.get("death_before_reload", 0.0))
	if not is_finite(death) or death < 0.0 or death + (score + 100.0) / 200.0 > 1.0000001: return ""
	var pct = (score + 100.0) / 2.0
	if pct > 0.0 and pct < 0.01: return "<0.01%"
	if pct > 99.99 and pct < 100.0: return ">99.99%"
	return "%.2f%%" % pct

func comparison_goal(first: Dictionary, other: Dictionary, kind: String) -> String:
	if raw_chance(first, kind).is_empty() or raw_chance(other, kind).is_empty(): return ""
	# Subtract before rounding. The calibrated estimate belongs to one policy only.
	var delta = (float(other.score) - float(first.score)) / 2.0
	var gap = absf(delta)
	if delta == 0.0: return t("备选与建议的原始估值相同")
	if gap < 0.01: return t("备选与建议相差不到 0.01 个百分点")
	var text = t("备选的估值%s %.2f 个百分点。") % [t("高") if delta > 0.0 else t("低"), gap]
	if gap < 1.0: text += t("小差距可能来自模型误差。")
	return text

func risk_tradeoff(first: Dictionary, other: Dictionary) -> String:
	# Called only with complete goal scores on the same scale. These two
	# disjoint failure events both use the current decision as denominator.
	# A conditional estimate after reloading would not add up this way.
	var now = []
	var later = []
	for row in [first, other]:
		var p = row.get("probabilities", {})
		if not row.has("score") or not p.has("death_before_reload"): return ""
		if absf(float(p.get("unresolved", 0.0))) > 1e-9: return ""
		var risk = float(p.death_before_reload)
		var loss = (100.0 - float(row.score)) / 200.0
		if not is_finite(risk) or not is_finite(loss): return ""
		if risk < -1e-7 or risk > loss + 1e-7 or loss > 1.0000001: return ""
		now.append(clampf(risk, 0.0, 1.0))
		later.append(maxf(0.0, loss - risk))
	var early = (float(now[1]) - float(now[0])) * 100.0
	var late = (float(later[1]) - float(later[0])) * 100.0
	if early * late >= 0.0 or minf(absf(early), absf(late)) < 0.005: return ""
	var verdict = t("两者约相抵。")
	if absf(early + late) >= 0.005:
		if early > 0:
			verdict = t("预计能补回本轮损失。") if early + late < 0 else t("预计补不回本轮损失。")
		else:
			verdict = t("预计能补回后续损失。") if early + late < 0 else t("预计补不回后续损失。")
	return t("从现在算，备选本轮失败风险%s %.2f，之后才失败的风险%s %.2f（百分点）。%s") % [
		t("增加") if early > 0 else t("减少"), absf(early), t("增加") if late > 0 else t("减少"), absf(late), verdict]

func comparison_detail(parent, first: Dictionary, other: Dictionary, kind: String):
	# Both columns start at this observation and follow their own later policy.
	var a = first.get("resources", {})
	var b = other.get("resources", {})
	var current = first.get("probabilities", {})
	var alternative = other.get("probabilities", {})
	var total = comparison_goal(first, other, kind)
	if not total.is_empty():
		var tradeoff = risk_tradeoff(first, other)
		if current.get("reload_alive") == 1.0 and alternative.get("reload_alive") == 1.0 and absf(first.score - other.score) >= 0.02:
			tradeoff = t("两种方案都能活着重装，估值差来自重装后的局面。")
		if other.score > first.score:
			# Match the global score band and the six-decimal comparisons in ranking.hpp.
			var best = float(other.score)
			for row in displayed_plan.get("ranking", []):
				best = maxf(best, float(row.get("score", best)))
			var band = 0.5 + 0.002 * absf(best)
			if best - first.score <= band + 0.00001 and current.has("death_before_reload") and alternative.has("death_before_reload"):
				var risk = roundi(current.death_before_reload * 1000000)
				var risk_b = roundi(alternative.death_before_reload * 1000000)
				var wins = roundi(current.get("win_before_reload", 0.0) * 1000000)
				var wins_b = roundi(alternative.get("win_before_reload", 1.0) * 1000000)
				if risk < risk_b:
					tradeoff = t("估值接近时优先保命。建议在本弹匣的死亡风险更低。")
				elif risk == risk_b and wins > wins_b:
					tradeoff = t("本弹匣死亡风险相同。估值接近时，优先选本弹匣更容易过关的方案。")
		if not tradeoff.is_empty():
			label(parent, tradeoff).add_theme_color_override("font_color", Color("96c9eb"))
	var rows = []
	var complete = true
	for p in [current, alternative]:
		if not p.has("win_before_reload") or not p.has("death_before_reload") or float(p.get("unresolved", 0.0)) != 0.0:
			complete = false
	if complete:
		rows.append([t("本弹匣过关"), chance_text(current.win_before_reload), chance_text(alternative.win_before_reload)])
		rows.append([t("本弹匣死亡"), chance_text(current.death_before_reload), chance_text(alternative.death_before_reload)])
		if current.has("reload_alive") and alternative.has("reload_alive"):
			rows.append([t("活着重装"), chance_text(current.reload_alive), chance_text(alternative.reload_alive)])
	elif current.has("death_lower") and alternative.has("death_lower") and current.has("policy_death_upper") and alternative.has("policy_death_upper"):
		rows.append([t("本弹匣死亡范围"), chance_range(current.death_lower, current.policy_death_upper),
			chance_range(alternative.death_lower, alternative.policy_death_upper)])
	if not a.is_empty() and not b.is_empty():
		rows.append([t("我方预计自用（件）"), "%.2f" % a.player_spent, "%.2f" % b.player_spent])
		rows.append([t("庄家预计自用（件）"), "%.2f" % a.dealer_spent, "%.2f" % b.dealer_spent])
		if maxf(a.player_stole, b.player_stole) > 0.001:
			rows.append([t("我方取用对方道具（件）"), "%.2f" % a.player_stole, "%.2f" % b.player_stole])
		if maxf(a.dealer_stole, b.dealer_stole) > 0.001:
			rows.append([t("庄家取用对方道具（件）"), "%.2f" % a.dealer_stole, "%.2f" % b.dealer_stole])
		for branch in ["win", "reload"]:
			var left = a.get(branch, {})
			var right = b.get(branch, {})
			# Missing conditional inventory is distinct from an empty inventory.
			var show_left = left.get("retained", false)
			var show_right = right.get("retained", false)
			if not show_left and not show_right: continue
			var condition = t("若过关，带入下关") if branch == "win" else t("若重装，补充前")
			for side in ["mine", "theirs"]:
				var who = t("我方") if side == "mine" else t("庄家")
				rows.append([condition + " · " + who, "%.2f" % left[side] if show_left else "—", "%.2f" % right[side] if show_right else "—"])
			var raw_left = show_left and left.has("estimated_success")
			var raw_right = show_right and right.has("estimated_success")
			if not total.is_empty() and (raw_left or raw_right):
				var goal = t("过关后再过下一关") if branch == "win" else t("重装后完成过关目标")
				rows.append([goal + t("（未校准）"), chance_text(left.estimated_success) if raw_left else "—",
					chance_text(right.estimated_success) if raw_right else "—"])
	if total.is_empty() and first.has("score") and other.has("score"):
		rows.append([t("搜索评分（不是胜率）"), "%.2f" % first.score, "%.2f" % other.score])
	if rows.is_empty(): return
	rows.push_front([t("本轮对照"), t("建议"), t("备选")])
	for i in rows.size():
		var row = HBoxContainer.new()
		parent.add_child(row)
		var changed = rows[i][1] != rows[i][2]
		for j in 3:
			var cell = label(row, rows[i][j])
			cell.add_theme_font_size_override("font_size", 15)
			if j > 0:
				cell.size_flags_horizontal = Control.SIZE_SHRINK_END
				cell.custom_minimum_size.x = 116
				cell.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
			var color = "e6c68a" if i == 0 else ("e3ebf2" if changed else "a3b2c3")
			if j == 2 and changed and i > 0: color = "a8d8ff"
			cell.add_theme_color_override("font_color", Color(color))

func show_first_move(result: Dictionary):
	var ranking = result.get("ranking", [])
	var debug = result.get("debug", {})
	var kind = ""
	if result.get("value_model") == "continuation" and debug.get("tree_complete", false):
		kind = str(result.get("goal_estimate", {}).get("kind", ""))
	var head = HBoxContainer.new()
	steps.add_child(head)
	var title = label(head, t("建议  %s") % action_label(result.action))
	title.add_theme_color_override("font_color", Color("e6c68a"))
	title.add_theme_font_size_override("font_size", 19)
	var rate = raw_chance(ranking[0], kind) if not ranking.is_empty() else ""
	if not rate.is_empty():
		var value = label(head, t("%s · 估计 %s") % [goal_name(kind), rate])
		value.autowrap_mode = TextServer.AUTOWRAP_OFF
		value.size_flags_horizontal = Control.SIZE_SHRINK_END
		value.add_theme_color_override("font_color", Color("91d5bf"))
		value.add_theme_font_size_override("font_size", 18)
		message(value, "各方案使用未校准的模型估值。", [], "tooltip_text")
	if ranking.size() < 2:
		if result.get("reused_plan", false):
			button(steps, "重新计算以比较其他首步", host._recalculate)
		elif ranking.size() == 1:
			label(steps, "本次只有一个候选动作。")
		else:
			label(steps, "本次没有候选列表，可重新计算。")
		return
	var choices = OptionButton.new()
	choices.name = "compare_actions"
	choices.fit_to_longest_item = false
	choices.clip_text = true
	choices.custom_minimum_size.y = 36
	choices.add_item(t("比较其他首步（%d 个备选，仅查看）") % (ranking.size() - 1))
	for i in range(1, ranking.size()):
		var summary = action_label(ranking[i].action)
		var chance = raw_chance(ranking[i], kind)
		if not rate.is_empty() and not chance.is_empty(): summary += "    " + chance
		choices.add_item(summary)
	steps.add_child(choices)
	var outcome = label(steps, "")
	outcome.name = "comparison"
	outcome.visible = false
	outcome.add_theme_font_size_override("font_size", 17)
	var note = label(steps, "只比较第一步，后续分别推演。选择不会执行，按 F9 停止自动。")
	note.add_theme_font_size_override("font_size", 14)
	note.add_theme_color_override("font_color", Color("b2c0d1"))
	var details = VBoxContainer.new()
	details.add_theme_constant_override("separation", 3)
	steps.add_child(details)
	details.name = "comparison_details"
	details.visible = false
	choices.item_selected.connect(func(i):
		var comparing = i > 0 and i < ranking.size()
		outcome.visible = comparing
		details.visible = comparing
		tabs.get_tab_control(0).scroll_vertical = 0
		for child in details.get_children():
			child.queue_free()
			details.remove_child(child)
		if not comparing:
			outcome.text = ""
			return
		var first = ranking[0]
		var other = ranking[i]
		var text = comparison_goal(first, other, kind)
		var color = Color("e6c68a")
		if text.is_empty():
			text = t("备选缺少完整过关估值，可比较本轮数据。")
		else:
			var gap = (float(other.score) - float(first.score)) / 2.0
			if absf(gap) >= 1.0: color = Color("92d9bf") if gap > 0.0 else Color("ffa996")
			text = t("原始估值  %s → %s") % [rate, raw_chance(other, kind)] + "\n" + text
		outcome.add_theme_color_override("font_color", color)
		outcome.text = text
		comparison_detail(details, first, other, kind)
	)

func clear_step_widgets():
	tabs.get_tab_control(0).scroll_vertical = 0
	# A second result may arrive before the frame ends. Detach old
	# controls now so new comparison controls keep their intended names.
	for child in steps.get_children():
		child.queue_free()
		steps.remove_child(child)

func show_plan(result):
	displayed_plan = result
	if compact_summary.has_meta("solver_text"): compact_summary.remove_meta("solver_text")
	compact_summary.text = action_label(result.action)
	clear_step_widgets()
	show_first_move(result)
	steps.add_child(HSeparator.new())
	if result.has("probabilities"):
		var probability = result.probabilities
		var basis = str(probability.get("death_upper_basis", ""))
		var lower = float(probability.get("death_lower", 0.0))
		var policy_upper = float(probability.get("policy_death_upper", minf(1.0, lower + float(probability.unresolved))))
		if basis == "proven_impossible" or basis == "can_force_survival":
			# Existence of a safe path does not identify every later action on it.
			var proof = t("排除主动冒险时，模型判定本弹匣安全") if basis == "proven_impossible" else t("这一步后存在保命路线，后续仍需选择安全分支")
			if float(probability.unresolved) > 0.0:
				proof += t("\n当前搜索路线的死亡范围 ") + chance_range(lower, policy_upper)
			else:
				proof += t("\n获胜 %s · 死亡 %s · 活着重装 %s") % [chance_text(probability.win_before_reload),chance_text(lower),chance_text(probability.reload_alive)]
			label(steps,proof)
		elif float(probability.unresolved) <= 0.0:
			label(steps,t("本弹匣模型概率 · 获胜 %s · 死亡 %s\n活着重装 %s") % [chance_text(probability.win_before_reload),chance_text(probability.death_before_reload),chance_text(probability.reload_alive)])
		elif float(probability.death_upper) <= 0.0:
			# Upper bound is already zero but this build does not know why. Print the zero and
			# name the basis instead of a "0.0%-0.0% (... still 7.9% unexamined)" range, which
			# is self-contradictory.
			label(steps,t("本弹匣内死亡上界已归零（来源 %s）\n获胜 %s · 活着重装 %s") % [basis,chance_text(probability.win_before_reload),chance_text(probability.reload_alive)])
		else:
			label(steps,t("本弹匣死亡概率 %s（下限为已算出的死亡概率，上限还包含 %s 没算完的部分）") % [chance_range(lower,probability.death_upper),chance_text(probability.unresolved)])
		label(steps,t("上述概率沿当前搜索路线计算，截止到本轮结束。后续改选可能改变结果。"))
	var debug = result.get("debug", {})
	if result.get("value_model") == "continuation":
		var horizon = t("通过本关")
		if debug.get("bank_on_win"): horizon = t("通过本关并收分")
		elif debug.get("stage") == 3: horizon = t("连过本关和下一关")
		var goal = result.get("goal_estimate", {})
		if goal.has("probability"):
			var ranked = result.get("ranking", [])
			var shown = not ranked.is_empty() and debug.get("tree_complete", false) and not raw_chance(ranked[0], str(goal.get("kind", ""))).is_empty()
			if not shown or goal.get("adjusted", false):
				var estimate = t("跨阶段估值 · %s的机会为 %s（模型估计）") % [horizon, chance_text(goal.probability)]
				if goal.get("adjusted", false):
					estimate += t("\n此处是建议的校准值，上方比较统一使用原始估值。") if shown else t("\n两关概率已校准，仅用于展示。")
				label(steps, estimate)
		else:
			label(steps,t("跨阶段估值 · 目标为%s。重装和过关后的收益由模型估算。") % horizon)
		compact_summary.text += t("  ·  跨阶段估值")
	elif bool(settings.use_continuation):
		label(steps,t("本次使用原评分，跨阶段估值未参与。"))
	if debug.get("engine") != null:
		var detail = t("C++ 加速") if debug.engine == "native" else "Python"
		var exact = debug.get("exact_chamber", {})
		if bool(debug.get("tree_complete", false)):
			detail += t(" · 本轮已算尽")
			compact_summary.text += t("  ·  已算尽")
		elif debug.has("tree_complete") or not exact.is_empty():
			detail += t(" · 本轮未算尽")
			detail += t("，仅有初始估值") if int(result.get("depth", 1)) == 0 else t("，采用已完成层")
			compact_summary.text += t("  ·  未算尽")
		if int(exact.get("workers", 0)) > 1:
			detail += t(" · %d 线程") % int(exact.workers)
		if debug.get("stage") != null:
			var after = t("清空双方道具") if debug.get("clear_after_win") else t("保留双方道具")
			if debug.get("bank_on_win"): after = t("收款")
			detail += t(" · 第 %d 阶段 · 胜后%s") % [int(debug.stage), after]
		if debug.get("stop_reason") == "memory_limit": detail += t(" · 达到内存上限")
		if debug.get("stop_reason") == "node_limit": detail += t(" · 达到节点上限")
		if debug.get("stop_reason") == "time_limit": detail += t(" · 达到时间上限")
		label(steps,detail)
	if result.has("score"):
		label(steps, t("局面评分 %s（不是胜率）") % str(result.score)).add_theme_color_override("font_color", Color("afbfce"))
	label(steps, "动作步骤").add_theme_color_override("font_color", Color("e6c68a"))
	var actions = result.get("steps", [result.action])
	for i in range(actions.size()):
		var text_value = "%02d   %s" % [i + 1, action_label(actions[i])]
		label(steps, text_value).add_theme_color_override("font_color", Color("e6c68a") if i == 0 else Color("d6dce5"))
	var reasons = {"observation":t("等待随机结果 / 新信息后重新计算"), "dealer_turn":t("庄家接手，观察其行动"), "reload":t("重新装弹后重新计算"), "combat_end":t("战斗结束"), "budget":t("已达到可验证的搜索范围"), "limit":t("后续步骤将在实际执行后更新")}
	label(steps, "↳ " + str(reasons.get(result.get("plan_stop", "budget"))))
	var ranking = result.get("ranking", [])
	if not ranking.is_empty():
		var text = resource_text(ranking[0].get("resources", {}))
		if not text.is_empty():
			label(steps, text)

	label(steps, t("确定性动作核对后沿用原计划；新信息、随机结果或局面偏差才重新搜索。"))
	# Whether a continuation was actually frozen for the next state, and whether the plan that was
	# supposed to serve this answer survived its check. Both come from the service
	# (`plan_frozen` / `plan_reuse_rejected`); before them the panel inferred it from the number of
	# steps, which said nothing about the cache.
	if bool(result.get("plan_reuse_rejected", false)):
		label(steps, t("原计划未通过核对，本结果来自新搜索。"))
	elif bool(result.get("plan_frozen", false)):
		label(steps, t("后续计划已冻结；下一步先核对，吻合则直接沿用。"))

func begin_search(checking_continuation := false):
	displayed_plan = {}
	message(compact_summary, "核对后续计划……" if checking_continuation else "正在计算下一步……")
	clear_step_widgets()
	if checking_continuation:
		# The service confirmed it froze a plan for this state, so a check really is happening --
		# but a check that does not agree still costs a full search, which is why this line does
		# not promise a short wait.
		label(steps, "服务端已冻结后续计划，正在核对是否仍然吻合……\n不吻合则改为重新搜索（会跑满当前预算）。")
	else:
		label(steps, "正在计算当前局面的下一步；上一结果已保留到本次计算开始。")

func show_search_progress(depth, score, stale, nodes, action):
	progress_data = [depth, score, stale, nodes, action]
	var action_text = action_label(action) if action is Dictionary else ""
	var line = t("精算中 · 深度 %s · 分数 %s · %s 节点") % [str(depth), str(score), str(nodes)]
	if stale != null: line += t(" · %.1f 秒无改进") % float(stale)
	if action_text != null and str(action_text) != "": line += t("\n当前最优：%s") % str(action_text)
	message(progress_label, line)
	progress_label.visible = not collapsed

func clear_search_progress():
	progress_data = []
	message(progress_label, "")
	progress_label.hide()

func expire_comparison():
	# An observation invalidates both branches. Retain the previous move through animations.
	if displayed_plan.is_empty(): return
	var move = displayed_plan.action
	displayed_plan = {}
	clear_step_widgets()
	message(compact_summary, "上一步建议  %s", [move])
	message(label(steps, ""), "上一步建议  %s", [move])
	label(steps, "局面已变化，等待观察完成后重新计算。")

func clear_plan():
	displayed_plan = {}
	message(compact_summary, "局面变化，等待重新计算")
	clear_step_widgets()
	label(steps, "局面已变化，等待观察完成后重新计算。")

func action_label(action) -> String:
	if action.type == "SHOOT": return t("射击自己") if action.target == "SELF" else t("射击庄家")
	var names = {"BEER":t("啤酒"),"MAGNIFIER":t("放大镜"),"CIGARETTE":t("香烟"),"HANDSAW":t("手锯"),"HANDCUFFS":t("手铐"),"BURNER_PHONE":t("电话"),"EXPIRED_MEDICINE":t("过期药"),"INVERTER":t("逆转器"),"ADRENALINE":t("肾上腺素")}
	var text_value = t("使用") + str(names.get(str(action.item), action.item))
	if action.get("steal") != null: text_value += t(" → 偷取") + str(names.get(str(action.steal), action.steal))
	return text_value
