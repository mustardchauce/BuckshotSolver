extends SceneTree

# Only the public end-of-run fields are needed. Any attempted interaction is an error.
class FinishedRun extends Node:
	var health_player = 0
	var health_opponent = 1
	var currentRound = 0
	var roundArray = []

func _initialize():
	for path in ["RoundManager", "ShellSpawner", "ShellEjectManager", "ShellExamine", "BurnerPhone", "ItemInteraction", "DealerIntelligence"]:
		assert(load("res://scripts/" + path + ".gd") != null)
	var folder = OS.get_executable_path().get_base_dir().get_base_dir()
	var script = load(folder.path_join("mod/overlay.gd"))
	if script == null:
		push_error("SOLVER_PARSE_FAILED")
		quit(1)
		return
	# The panel is loaded by the overlay itself, on a plain Variant, so a panel that fails to
	# COMPILE turns every `ui.X` into a silent no-op and this script used to pass anyway
	# (2026-09-19: solver_panel.gd had a parse error and everything here still printed PASSED).
	var panel = load(folder.path_join("mod/solver_panel.gd"))
	if panel == null or not panel.can_instantiate():
		push_error("SOLVER_PANEL_PARSE_FAILED")
		quit(1)
		return
	var ui = script.new()
	ui.name = "BuckshotSolverOverlay"
	root.add_child.call_deferred(ui)
	call_deferred("_validate",ui)
func _validate(ui):
	ui.public_event("load",[1,1])
	assert(ui.beliefs.size() == 2)
	ui.public_event("reveal",[0,"blank"])
	assert(ui.beliefs == [[0,1]])
	ui.public_event("flip",[])
	assert(ui.beliefs == [[1,1]])
	ui.public_event("pop",["live"])
	assert(ui.beliefs == [[1]])
	if ui.mode.item_count != 1 or not ui.ui.settings.use_continuation or ui.service_url != OS.get_environment("SOLVER_ENDPOINT") or not "var using_steam = false" in FileAccess.get_file_as_string("res://scripts/GlobalVariables.gd"):
		push_error("Unexpected public play defaults")
		quit(1)
		return
	var data = JSON.parse_string(FileAccess.get_file_as_string(OS.get_executable_path().get_base_dir().get_base_dir().path_join("test_opening.json")))
	var http = HTTPRequest.new()
	root.add_child(http)
	http.timeout = 20
	var expected = ["MAGNIFIER", "SELF", "OPPONENT"]
	if typeof(data) != TYPE_ARRAY or data.size() != expected.size():
		push_error("Invalid synthetic test sequence")
		quit(1)
		return
	for i in range(data.size()):
		var req = data[i]
		if http.request(ui.service_url, ["Content-Type: application/json"], HTTPClient.METHOD_POST, JSON.stringify(req)) != OK:
			quit(1)
			return
		var response = await http.request_completed
		var result = JSON.parse_string(response[3].get_string_from_utf8())
		if response[1] != 200 or result.get("mode","") != "public":
			push_error("Public HTTP regression: " + str(response[1]) + " / " + response[3].get_string_from_utf8().left(190))
			quit(1)
			return
		if i == 0 and not _test_languages(ui, result):
			push_error("Solver panel language test failed")
			quit(1)
			return
		var action = result.get("action", {})
		var selected = action.get("item") if action.get("type") == "USE_ITEM" else action.get("target")
		if selected != expected[i] or abs(result.get("score", 0) - 100.0) > 0.0002:
			push_error("Synthetic opening failed at step " + str(i + 1))
			quit(1)
			return
	print("SOLVER_GODOT_TESTS_PASSED")
	quit()

func _choose(panel, index: int):
	panel.language_picker.select(index)
	panel.language_picker.item_selected.emit(index)

func _test_languages(ui, result) -> bool:
	var panel = ui.ui
	var locale = TranslationServer.get_locale()
	var original = ui.public_history.duplicate(true)
	var action = {"type":"USE_ITEM", "item":"ADRENALINE", "steal":"MAGNIFIER"}
	var release = OS.get_environment("SOLVER_RELEASE")
	if release.is_empty(): return false
	_choose(panel, 0)
	if panel.header_title.text != (("求解器 " if panel.collapsed else "恶魔轮盘 / 求解器 ") + release): return false
	if panel.tabs.get_tab_title(1) != "常规" or ui.apply_button.text != "执行一步": return false
	ui._set_execution(2)
	var epoch = ui.execution_epoch
	panel.begin_search()
	panel.show_search_progress(4, 50, 1.5, 1000, action)
	_choose(panel, 1)
	if panel.header_title.text != (("Solver " if panel.collapsed else "BuckshotSolver ") + release): return false
	if panel.language_picker.disabled or panel.settings.language != "en": return false
	if panel.tabs.get_tab_title(1) != "General" or ui.apply_button.text != "Play step": return false
	if not panel.progress_label.text.contains("Use Adrenaline → Steal Magnifying Glass"): return false
	if not panel.full_auto.button_pressed or ui.execution_mode != 2 or ui.execution_epoch != epoch: return false
	if not panel.full_auto.tooltip_text.contains("F9") or ui.mode.get_item_text(0) != "Public information": return false
	panel.clear_search_progress()
	panel.show_plan(result)
	if not panel.compact_summary.text.contains("Magnifying Glass"): return false
	var choices = panel.steps.get_node_or_null("compare_actions")
	if choices == null or choices.item_count < 2: return false
	if choices.item_count > 1:
		choices.select(1)
		choices.item_selected.emit(1)
		if not panel.steps.get_node("comparison").text.contains("Alternative"): return false
	_choose(panel, 0)
	if not panel.compact_summary.text.contains("放大镜"): return false
	if panel.steps.get_node("compare_actions").selected != 1: return false
	var finished = FinishedRun.new()
	ui.round_manager = finished
	ui._process(0.55)
	ui.round_manager = null
	finished.free()
	_choose(panel, 1)
	if ui.execution_mode != 0 or panel.full_auto.button_pressed: return false
	if ui.info.text != "Run over. Auto play stopped.": return false
	if not panel.compact_summary.text.contains("stopped"): return false
	if ui.public_history != original or TranslationServer.get_locale() != locale: return false
	print("SOLVER_LANGUAGE_TESTS_PASSED")
	return true
