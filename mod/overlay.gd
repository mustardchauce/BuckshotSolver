extends CanvasLayer

var ui
var memory_request: HTTPRequest
var memory_busy := false
var releasing_memory := false
var memory_tick := 5.0
var execution_mode := 0
var execution_epoch := 0
var next_action_at := 0
var action_started_at := 0
var terminal_recorded := false
var request_serial := 0
var active_client_id := ""
var completion_callback: Callable
var settings_ready_at := 0
var retry_ready_at := 0
var force_next_search := false
var pending_force := false
var continuation_hint := false
# Tracking-conflict recovery (服务端 409 + tracking_reset_available). When the tracker cannot
# reconcile this snapshot with the history it retained, the service offers an EXPLICIT rebuild
# instead of only an error: `tracking_reset_pending` asks for it once for the current position,
# and `tracking_reset_key` remembers which position already used its one attempt, so a conflict
# that survives the rebuild still stops the run rather than looping.
var tracking_reset_pending := false
var tracking_reset_key := ""
var round_manager: Node
var panel: PanelContainer
var info: Label
var mode: OptionButton
var apply_button: Button
var auto_button: CheckButton
var request: HTTPRequest
var cancel_request: HTTPRequest
var cancel_pending := false
# Live view of the search that is running right now (10/A4). The panel used to have nothing to
# say between "正在计算" and the final answer, so a long budget looked like a hang. These fields
# hold the newest /progress row, the position it belongs to, and whether the search we are
# waiting on is one we asked to stop (so its 409 is expected, not an error).
var progress_request: HTTPRequest
var progress_busy := false
var progress_tick := 0.0
var live_progress: Dictionary = {}
var live_key := ""
var expect_cancel := false
var service_url := OS.get_environment("SOLVER_ENDPOINT")
var beliefs: Array = []
var dealer_phone_masks: Dictionary = {0: 1.0}
var public_history: Array = []
var load_id := 0
var session_id := ""
var replay_file: FileAccess
var revision := 0
var delay := 0.0
var pending_key := ""
var last_key := ""
var last_result: Dictionary = {}
var busy := false
var executing := false
var last_state: Dictionary = {}
const ITEM_NAMES = {"MAGNIFIER":"magnifying glass", "CIGARETTE":"cigarettes", "BEER":"beer", "HANDSAW":"handsaw", "HANDCUFFS":"handcuffs", "BURNER_PHONE":"burner phone", "EXPIRED_MEDICINE":"expired medicine", "INVERTER":"inverter", "ADRENALINE":"adrenaline"}

func _ready():
	session_id = str(Time.get_unix_time_from_system()) + "-" + str(get_instance_id())
	var replay_dir = OS.get_executable_path().get_base_dir().get_base_dir().path_join("replays")
	if OS.get_cmdline_args().has("--script"): replay_dir = replay_dir.path_join("tests")
	DirAccess.make_dir_recursive_absolute(replay_dir)
	replay_file = FileAccess.open(replay_dir.path_join(session_id + ".jsonl"), FileAccess.WRITE)
	layer = 100
	# NOTE (2026-09-19): `load(...).new()` on a panel script that FAILS TO COMPILE returns null
	# and every later `ui.X` on it is silently a no-op -- the overlay still prints
	# BUCKSHOT_SOLVER_OVERLAY_READY and still answers, so the mod looks alive while the whole
	# panel is missing. That is exactly what happened while adding the search-progress line, and
	# neither mod/validate.gd nor the live bridge noticed. Say it out loud instead.
	var panel_script = load(OS.get_executable_path().get_base_dir().get_base_dir().path_join("mod/solver_panel.gd"))
	if panel_script == null or not panel_script.can_instantiate():
		push_error("SOLVER_PANEL_LOAD_FAILED: mod/solver_panel.gd did not compile")
	else:
		ui = panel_script.new()
		ui.build(self)
	memory_request = HTTPRequest.new()
	memory_request.timeout = 15.0
	memory_request.request_completed.connect(_memory_completed)
	add_child(memory_request)
	request = HTTPRequest.new()
	request.timeout = 18.0
	add_child(request)
	cancel_request = HTTPRequest.new()
	cancel_request.timeout = 5
	cancel_request.request_completed.connect(func(_r,_c,_h,_b): cancel_pending = false)
	add_child(cancel_request)
	progress_request = HTTPRequest.new()
	progress_request.timeout = 5
	progress_request.request_completed.connect(_progress_completed)
	add_child(progress_request)
	# Keep the replay format number independent of the displayed release.
	_record({"session_start":session_id,"version":4,"solver_version":OS.get_environment("SOLVER_RELEASE")})
	print("BUCKSHOT_SOLVER_OVERLAY_READY")

func _mode_changed(_index):
	_stop_execution("信息来源已切换")
	ui.refresh_value_controls()
	ui.clear_plan()
	last_key = ""
	last_result = {}
	apply_button.disabled = true
	ui.message(info, "已切换模式，等待玩家回合重新计算。")

func _input(event):
	if event is InputEventKey and event.pressed and not event.echo and event.keycode == KEY_F9:
		_stop_execution("已停止；正在播放的游戏动作会自然结束")
		get_viewport().set_input_as_handled()

	if event is InputEventKey and event.pressed and not event.echo and event.keycode == KEY_F8:
		panel.visible = not panel.visible
		get_viewport().set_input_as_handled()

func blocks_game_pointer() -> bool:
	if not is_instance_valid(panel) or not panel.visible: return false
	return Rect2(panel.position,panel.size * panel.scale).has_point(get_viewport().get_mouse_position()) or mode.get_popup().visible or ui.has_open_menu()

func public_event(kind: String, args: Array):
	if execution_mode == 1 and kind in ["dealer_turn", "dealer_shoot", "dealer_item", "load"]:
		_stop_execution("本回合执行完成")
	# Keep the last recommendation visible through animations and state events.
	# It is replaced only when the next search actually begins.
	if kind == "load":
		terminal_recorded = false
		load_id += 1
	var event = {"kind":kind,"args":args.duplicate(true)}
	public_history.append(event)
	_record({"event":event,"load":load_id})
	revision += 1
	if ui != null: ui.expire_comparison()
	last_result = {}
	if is_instance_valid(apply_button): apply_button.disabled = true
	if kind == "load":
		dealer_phone_masks = {0: 1.0}
		beliefs = []
		var n = int(args[0]) + int(args[1])
		for mask in range(1 << n):
			var seq: Array = []
			var lives := 0
			for i in range(n):
				var bit = (mask >> i) & 1
				seq.append(bit)
				lives += bit
			if lives == int(args[0]): beliefs.append(seq)
	elif kind == "pop":
		var shifted: Dictionary = {}
		for mask in dealer_phone_masks:
			var next_mask = int(mask) >> 1
			shifted[next_mask] = shifted.get(next_mask, 0.0) + dealer_phone_masks[mask]
		dealer_phone_masks = shifted
		var kept: Array = []
		var shell = 1 if str(args[0]) == "live" else 0
		for seq in beliefs:
			if seq.size() > 0 and seq[0] == shell:
				var next = seq.slice(1)
				if not kept.has(next): kept.append(next)
		beliefs = kept
	elif kind == "dealer_phone":
		# Only the visible use and chamber length; never the actual chosen slot.
		var count = int(args[0])
		var expanded: Dictionary = {}
		for mask in dealer_phone_masks:
			for pos in range(1, count):
				var index = pos - 1 if pos == 8 else pos
				var next_mask = int(mask) | (1 << index)
				expanded[next_mask] = expanded.get(next_mask, 0.0) + dealer_phone_masks[mask] / (count - 1)
		dealer_phone_masks = expanded
	elif kind == "flip":
		for seq in beliefs:
			if seq.size() > 0: seq[0] = 1 - seq[0]
	elif kind == "reveal":
		var kept: Array = []
		var pos = int(args[0])
		var shell = 1 if str(args[1]) == "live" else 0
		for seq in beliefs:
			if pos < seq.size() and seq[pos] == shell: kept.append(seq)
		beliefs = kept

func _process(delta):
	_keep_overlay_pointer_visible()
	memory_tick += delta
	if memory_tick >= 1.0 and not memory_busy:
		memory_tick = 0.0
		_poll_memory()
	progress_tick += delta
	if busy and not progress_busy and progress_tick >= 0.6:
		progress_tick = 0.0
		_poll_progress()
	if executing and Time.get_ticks_msec() - action_started_at > 30000 and execution_mode != 0:
		_stop_execution("动作等待超时，请检查游戏状态")
	delay += delta
	if delay < 0.5: return
	delay = 0.0
	if not is_instance_valid(round_manager):
		if execution_mode != 0: _stop_execution("对局已关闭，自动操作已停止")
		apply_button.disabled = true
		ui.turn_button.disabled = true
		return
	ui.release_button.disabled = busy or executing or memory_busy
	apply_button.disabled = executing or not _is_ready() or (last_result.is_empty() and not _has_live_incumbent())
	ui.turn_button.disabled = not _is_ready() or execution_mode != 0 or executing
	_drive_full_auto_transitions()
	if round_manager.health_player <= 0 or round_manager.health_opponent <= 0:
		if not terminal_recorded:
			terminal_recorded = true
			_record({"terminal":{"hp":round_manager.health_player,"dealer_hp":round_manager.health_opponent,"load":load_id,"revision":revision}})
		if round_manager.health_player <= 0:
			if execution_mode != 0:
				_stop_execution("本局结束，已停止自动操作")
		elif execution_mode == 1:
			_stop_execution("本回合执行完成")
		elif execution_mode == 2:
			ui.message(ui.status_label, "● 单局自动 · 等待下一阶段 / 加倍")
		return
	if execution_mode != 0 and not busy and not executing and Time.get_ticks_msec() >= next_action_at:
		if not last_result.is_empty() and _is_ready(): _execute()
		else: _calculate()
	elif (auto_button.button_pressed or force_next_search) and not busy and not executing: _calculate()

func _poll_progress():
	"""Ask the service what the running search has found so far (GET /progress, 10/A4)."""
	if progress_busy: return
	progress_busy = true
	if progress_request.request(service_url.get_base_dir() + "/progress", [],
			HTTPClient.METHOD_GET) != OK:
		progress_busy = false

func _progress_completed(result, code, _headers, body):
	progress_busy = false
	if result != HTTPRequest.RESULT_SUCCESS or code != 200: return
	var parsed = JSON.parse_string(body.get_string_from_utf8())
	if not parsed is Dictionary: return
	# Only this session, and only the position we are actually computing: the service keeps the
	# last answer around after it finishes, so without these two checks a stale row could be
	# shown as the live incumbent of a new position.
	if str(parsed.get("session", "")) != session_id: return
	var key = _state_key(_snapshot())
	if key == "" or key != pending_key: return
	live_progress = parsed
	live_key = key
	if not parsed.get("depth"): return
	var incumbent = parsed.get("incumbent")
	var action = incumbent.get("action") if incumbent is Dictionary else null
	ui.show_search_progress(parsed.get("depth"), incumbent.get("score") if incumbent is Dictionary else null,
		parsed.get("improved_age_s"), parsed.get("nodes"), action)

func _has_live_incumbent() -> bool:
	return (busy and not live_progress.is_empty() and live_key != ""
		and live_key == _state_key(_snapshot())
		and live_progress.get("incumbent") is Dictionary
		and live_progress["incumbent"].get("action") != null)

func _adopt_incumbent():
	"""Stop waiting and take the best candidate the running search has published so far.

	POST /cancel makes the service return its partial answer with 409 -- which `_completed`
	swallows on purpose when `expect_cancel` is set, because we are not interested in that
	response: the incumbent is already in `live_progress`, and the game state is about to change.
	"""
	if not _has_live_incumbent(): return false
	var incumbent = live_progress["incumbent"]
	expect_cancel = true
	_cancel_search()
	busy = false
	last_result = {"action":incumbent.action, "steps":[incumbent.action],
		"score":incumbent.get("score"), "probabilities":incumbent.get("probabilities"),
		"provisional":true, "depth":live_progress.get("depth"),
		"request_id":live_progress.get("request_id")}
	last_key = live_key
	_record({"adopt_incumbent":{"depth":live_progress.get("depth"),"score":incumbent.get("score"),
		"improved_age_s":live_progress.get("improved_age_s"),"revision":revision}})
	ui.message(info, "已采用搜索中途的最优候选（深度 %s，分数 %s）", [str(live_progress.get("depth")), str(incumbent.get("score"))])
	return true

func _awaiting_public_result() -> bool:
	# The interaction flag can stay enabled briefly after the action event.
	# Wait for the next pop or load to avoid sending stale counters.
	return not public_history.is_empty() and public_history.back().get("kind", "") in ["player_shoot", "dealer_shoot"]

func _is_ready() -> bool:
	if _awaiting_public_result(): return false
	if not is_instance_valid(round_manager): return false
	if round_manager.currentRound >= round_manager.roundArray.size(): return false
	if not is_instance_valid(round_manager.roundArray[round_manager.currentRound]): return false
	if round_manager.health_player <= 0 or round_manager.health_opponent <= 0: return false
	if round_manager.perm.inter.stealing: return false
	for branch in round_manager.perm.interactionBranchArray:
		if branch.interactionAlias == "shotgun": return branch.interactionAllowed
	return false

func is_full_auto() -> bool:
	return execution_mode == 2

func _keep_overlay_pointer_visible():
	if ui == null or not is_instance_valid(panel) or not panel.visible: return
	if DisplayServer.get_name() == "headless": return
	if not bool(ui.settings.get("keep_cursor_visible", true)): return
	if is_instance_valid(round_manager) and is_instance_valid(round_manager.cursor) and round_manager.cursor.controller_active: return
	if Input.get_mouse_mode() != Input.MOUSE_MODE_VISIBLE: Input.set_mouse_mode(Input.MOUSE_MODE_VISIBLE)

func _drive_full_auto_transitions():
	if execution_mode != 2 or not is_instance_valid(round_manager): return
	if round_manager.health_player <= 0: return
	var item_manager = round_manager.itemManager
	if is_instance_valid(item_manager) and item_manager.has_method("SolverAutoDistribute") and item_manager.interaction_intake.interactionAllowed:
		item_manager.SolverAutoDistribute()
		ui.message(ui.status_label, "● 单局自动 · 正在领取并摆放道具")
	if round_manager.btnParent_doubleor.visible and round_manager.intbranch_yes.interactionAllowed:
		ui.message(ui.status_label, "● 单局自动 · 继续加倍")
		round_manager.Response(true)

func _value_model(public_data: Dictionary) -> String:
	if mode.selected == 0 and bool(ui.settings.get("use_continuation", false)) and public_data.get("endless", false) and public_data.get("stage") in [1, 2, 3]:
		return "continuation"
	return "linear"

func _snapshot() -> Dictionary:
	if not _is_ready(): return {}
	var mine: Array = []
	var theirs: Array = []
	for obj in round_manager.itemManager.itemSpawnParent.get_children():
		if obj.get_child_count() < 2: continue
		var branch = obj.get_child(1)
		if not (branch is InteractionBranch): continue
		if branch.itemName == "": continue
		if branch.isPlayerSide: mine.append(branch.itemName)
		else: theirs.append(branch.itemName)
	mine.sort()
	theirs.sort()
	var phone_prior: Array = []
	for mask in dealer_phone_masks: phone_prior.append([int(mask), dealer_phone_masks[mask]])
	var public_data = {"hp":round_manager.health_player, "dealer_hp":round_manager.health_opponent,
		"dealer_phone_prior":phone_prior,
		# HealthCounter uses the first round's health cap for the entire batch.
		"max_hp":round_manager.roundArray[0].startingHealth,
		"items":mine,"dealer_items":theirs,"beliefs":beliefs,
		"self_cuffed":round_manager.playerCuffed and not round_manager.playerAboutToBreakFree,
		"dealer_cuffed":round_manager.dealerCuffed and not round_manager.dealerAI.dealerAboutToBreakFree,
		"self_recovering":round_manager.playerCuffed and round_manager.playerAboutToBreakFree,
		"dealer_recovering":round_manager.dealerCuffed and round_manager.dealerAI.dealerAboutToBreakFree,
		"sawed":round_manager.barrelSawedOff,"endless":round_manager.endless,
		"retain_items":not round_manager.itemManager.newBatchHasBegun}
	# A reload and a stage victory have different inventory rules. Only
	# transmit a stage when the public endless counter is actually available.
	if round_manager.endless:
		var data = round_manager.get("playerData")
		if data != null:
			var batch = data.get("currentBatchIndex")
			if batch != null and int(batch) in [0, 1, 2]:
				public_data["stage"] = int(batch) + 1
	var result = {"mode":"public", "public":public_data,
		"engine":"auto",
		"value_model":_value_model(public_data),
		"session":session_id,"load_id":load_id,"history":public_history,
		"seconds":ui.settings.seconds, "max_nodes":ui.settings.max_nodes,"max_depth":ui.settings.max_depth,
		"reserve_weight":ui.settings.reserve_weight,"extended_budget":ui.settings.extended_budget,"revision":revision}
	return result

func _state_key(data: Dictionary) -> String:
	return JSON.stringify(data)

func _calculate():
	if busy or executing or releasing_memory or cancel_pending: return
	if Time.get_ticks_msec() < settings_ready_at or Time.get_ticks_msec() < retry_ready_at: return
	if is_instance_valid(round_manager) and not round_manager.endless:
		ui.message(info, "当前仅验证无尽模式，请进入无尽对局。")
		return
	var data = _snapshot()
	if data.is_empty(): return
	if mode.selected == 0 and (beliefs.is_empty() or beliefs[0].is_empty()):
		ui.message(info, "公开观察记录不完整，请等待下一次装弹。")
		return
	var key = _state_key(data)
	if key == last_key: return
	_record({"snapshot":data})
	last_state = data
	pending_key = key
	last_result = {}
	live_progress = {}
	live_key = ""
	expect_cancel = false
	busy = true
	apply_button.disabled = true
	if continuation_hint: ui.message(info, "正在核对后续计划；吻合则直接继续……")
	else: ui.message(info, "正在更新公开记录并搜索……（预算 %.2f 秒）", [float(ui.settings.seconds)])
	ui.begin_search(continuation_hint)
	ui.clear_search_progress()
	ui.message(ui.status_label, "● 正在核对后续计划" if continuation_hint else "● 正在搜索下一步")
	request.timeout = float(ui.settings.seconds) + 15.0
	request_serial += 1
	active_client_id = session_id + ":" + str(request_serial)
	if completion_callback.is_valid() and request.request_completed.is_connected(completion_callback): request.request_completed.disconnect(completion_callback)
	completion_callback = _completed.bind(request_serial)
	request.request_completed.connect(completion_callback)
	var payload = data.duplicate(true)
	payload["client_request_id"] = active_client_id
	payload["force_recompute"] = force_next_search
	if tracking_reset_pending:
		# The service offered an explicit rebuild after a tracking conflict (409 +
		# tracking_reset_available); ask for it once and clear the latch.
		payload["reset_tracking"] = true
		tracking_reset_pending = false
	# "Stop when nothing better has turned up for X seconds" (10/A4). 0 keeps the fixed clock.
	if float(ui.settings.stall_seconds) > 0.0:
		payload["stall_seconds"] = float(ui.settings.stall_seconds)
	else:
		payload.erase("stall_seconds")
	pending_force = force_next_search
	force_next_search = false
	_record({"search_request":{"client_request_id":active_client_id,"continuation_check":continuation_hint,"force_recompute":payload.force_recompute,"revision":revision}})
	var err = request.request(service_url, ["Content-Type: application/json"], HTTPClient.METHOD_POST, JSON.stringify(payload))
	if err != OK:
		busy = false
		_stop_execution("本地求解服务未连接，请用启动脚本打开游戏。")
		last_key = pending_key

func tracking_conflict_decision(code: int, body_text: String, key: String) -> String:
	"""What a non-200 answer means: 'error' | 'busy' | 'rebuild' | 'stop'.

	Kept pure (no HTTP, no panel) so mod/test_ui.gd can drive the interesting branch directly:
	reaching a real tracker conflict needs a live service whose reconstruction disagrees with the
	client's snapshot, which the corpus produced exactly once in 502 requests.
	"""
	if code != 409: return "error"
	if body_text.contains("Solver busy"): return "busy"
	var conflict = JSON.parse_string(body_text)
	if conflict is Dictionary and bool(conflict.get("tracking_reset_available", false)):
		# One rebuild per position, and only one in flight: a conflict that survives the rebuild
		# means the snapshot itself is unusable, and looping on it would burn the run.
		if not tracking_reset_pending and tracking_reset_key != key: return "rebuild"
		return "stop"
	return "error"

func _tracking_conflict_reason(body_text: String) -> String:
	var conflict = JSON.parse_string(body_text)
	if conflict is Dictionary: return str(conflict.get("reason", ""))
	return ""

func _completed(result, code, _headers, body, generation := -1):
	if generation >= 0 and generation != request_serial: return
	busy = false
	ui.clear_search_progress()
	live_progress = {}
	live_key = ""
	if expect_cancel:
		# We asked for this one to stop so the incumbent could be executed; its 409 is the
		# expected end of that request, not a failure to report.
		expect_cancel = false
		return
	if _state_key(_snapshot()) != pending_key: return
	if code == 409:
		var body_text = body.get_string_from_utf8()
		var decision = tracking_conflict_decision(code, body_text, pending_key)
		if decision == "busy":
			force_next_search = pending_force
			last_key = ""
			retry_ready_at = Time.get_ticks_msec() + 500
			ui.message(info, "等待上一项计算退出……")
			return
		if decision == "rebuild":
			# The tracker could not reconcile this snapshot with the history it kept. Take the
			# service's explicit offer to rebuild from the CURRENT public snapshot, once per
			# position, and say so -- an announced, recorded rebuild, never a silent reset (the
			# service still refuses to reset itself; see public_tracker.PublicTrackingError).
			tracking_reset_pending = true
			tracking_reset_key = pending_key
			_record({"tracking_reset":{"reason":_tracking_conflict_reason(body_text),"revision":revision,"session":session_id}})
			ui.message(info, "公开记录与模型重建不一致（%s），正按当前盘点重建追踪……", [_tracking_conflict_reason(body_text)])
			last_key = ""
			retry_ready_at = Time.get_ticks_msec() + 500
			return
		if decision == "stop":
			_record({"solver_error":body_text,"http_code":code,"revision":revision})
			last_result = {}
			last_key = pending_key
			_stop_execution("公开追踪无法重建（%s），已停止执行；请在下次装弹后继续。", [_tracking_conflict_reason(body_text)])
			return
	if result != HTTPRequest.RESULT_SUCCESS or code != 200:
		_record({"solver_error":body.get_string_from_utf8(),"http_code":code,"revision":revision})
		last_result = {}
		last_key = pending_key
		_stop_execution("求解暂停：%s\n公开记录已保存；局面变化后再计算。", [body.get_string_from_utf8().left(200)])
		return
	var parsed = JSON.parse_string(body.get_string_from_utf8())
	if not parsed is Dictionary or not parsed.has("action"):
		last_key = pending_key
		_stop_execution("服务返回的建议无效")
		return
	last_key = pending_key
	last_result = parsed
	continuation_hint = false
	if mode.selected == 0: _record({"suggestion":parsed,"load":load_id})
	ui.message(info, "搜索深度 %s  ·  %s 节点  ·  %s 毫秒%s", [parsed.depth, parsed.nodes, parsed.elapsed_ms, "\n已达到预算，采用已完成搜索的建议" if parsed.get("budget_hit", false) else ""])
	if parsed.get("reused_plan",false):
		ui.message(info, "已核对局面，沿用原计划（未重新搜索）\n原搜索深度 %s · 原耗时 %s 毫秒", [parsed.source_search.depth,parsed.source_search.elapsed_ms])
	elif parsed.get("plan_reuse_rejected",false):
		# The stored plan was checked and refused, so this answer comes from a fresh search. Say
		# which: otherwise a rejection is indistinguishable from a plain recalculation, and the
		# time it costs is invisible (see plan_cache.verify_reuse).
		ui.message(info, "原计划未通过核对，已改用新搜索的结果\n搜索深度 %s · %s 节点 · %s 毫秒", [parsed.depth, parsed.nodes, parsed.elapsed_ms])
	var tracking_info = parsed.get("tracking", {})
	if tracking_info is Dictionary and bool(tracking_info.get("tracking_reset", false)):
		# The rebuild this panel asked for went through: the retained history and the private
		# memory derived from it were dropped, and this answer rests on the current snapshot only.
		tracking_reset_key = ""
		ui.prepend_notice(info, "公开追踪已按当前盘点重建（历史假设已丢弃）\n")
	ui.show_plan(parsed)
	apply_button.disabled = false

func _execute():
	# Interrupt-and-execute (10/A4): if the button is pressed while a search is still running and
	# that search has already published a candidate, adopt it instead of waiting the budget out.
	if busy and last_result.is_empty() and _has_live_incumbent():
		if not _adopt_incumbent(): return
	if executing or busy or releasing_memory or cancel_pending or last_result.is_empty(): return
	if _state_key(_snapshot()) != last_key:
		ui.expire_comparison()
		ui.message(info, "局面已变化，请重新计算。")
		last_result = {}
		last_key = ""
		apply_button.disabled = true
		return
	var action = last_result.action
	# Announce "verifying the continuation" only when the service says it actually froze a plan for
	# the next state. This used to read `steps.size() > 1`, which says nothing about the cache: on a
	# position whose search never resolved there is no stored plan, so the label promised a check
	# that could not happen and the full budget ran anyway -- measured 28 times at a median 124 s
	# each (tests/plan_reuse_audit.txt, 2026-09-19). A service from before `plan_frozen` reports
	# nothing, which reads as "no plan" and falls back to the honest wording.
	continuation_hint = bool(last_result.get("plan_frozen", false))
	executing = true
	action_started_at = Time.get_ticks_msec()
	var epoch = execution_epoch
	apply_button.disabled = true
	ui.message(ui.status_label, "● 正在执行：%s", [action])
	_record({"execute":{"action":action,"source_request_id":last_result.get("request_id"),"reused_plan":last_result.get("reused_plan",false),"revision":revision}})
	if action.type == "SHOOT":
		var gun = round_manager.dealerAI.shotgunShooting
		gun.GrabShotgun()
		await get_tree().create_timer(0.65).timeout
		# Once grabbed, finish this single shot even if Stop was pressed.
		gun.btnParent_shootingChoice.visible = false
		await gun.Shoot("self" if action.target == "SELF" else "dealer")
	else:
		var name = ITEM_NAMES.get(str(action.item), "")
		var obj = _find_item(name)
		if obj != null: await round_manager.perm.inter.PickupItemFromTable(obj,name)
		else: _stop_execution("建议道具当前不可选，已停止执行")
		if action.get("steal") != null and obj != null:
			var ready_to_steal := false
			for i in range(120):
				await get_tree().create_timer(0.1).timeout
				if round_manager.perm.inter.stealing and round_manager.perm.inter.stealing_fs:
					ready_to_steal = true
					break
			if ready_to_steal:
				var stolen_name = ITEM_NAMES.get(str(action.steal), "")
				var stolen = _find_item(stolen_name, false)
				if stolen != null: await round_manager.perm.inter.PickupItemFromTable(stolen,stolen_name)
				else: _stop_execution("建议偷取的道具当前不可选，请手动处理。")
			else: _stop_execution("未进入偷取窗口，已停止执行。")
	executing = false
	next_action_at = Time.get_ticks_msec() + int(float(ui.settings.action_delay) * 1000)
	if epoch != execution_epoch: apply_button.disabled = true
	last_key = ""
	last_result = {}

func _find_item(item: String, player_side := true):
	for obj in round_manager.itemManager.itemSpawnParent.get_children():
		if obj.get_child_count() < 2: continue
		var b = obj.get_child(1)
		if b is InteractionBranch and b.isPlayerSide == player_side and b.itemName == item and b.interactionAllowed and not b.interactionInvalid: return obj
	return null

func _record(data: Dictionary):
	if replay_file != null:
		data["time"] = Time.get_unix_time_from_system()
		replay_file.store_line(JSON.stringify(data))
		replay_file.flush()

func _set_execution(value):
	if value == 1 and not _is_ready(): return
	execution_mode = value
	execution_epoch += 1
	ui.full_auto.set_pressed_no_signal(value == 2)
	ui.message(ui.compact_auto, "单局自动：开" if value == 2 else "单局自动：关")
	ui.message(ui.status_label, ["● 建议模式", "● 正在执行本回合", "● 单局自动 · 等待可操作局面"][value])
	if value != 0:
		# Keep the existing answer whenever its objective is unchanged.
		next_action_at = Time.get_ticks_msec() + int(float(ui.settings.action_delay) * 1000)

func _stop_execution(message, values: Array = []):
	_set_execution(0)
	continuation_hint = false
	force_next_search = false
	if busy:
		_cancel_search()
		last_key = _state_key(_snapshot())
		last_result = {}
	ui.message(info, message, values)
	ui.message(ui.compact_summary, message, values)

func _invalidate_settings():
	if busy: _cancel_search()
	settings_ready_at = Time.get_ticks_msec() + 750
	continuation_hint = false
	last_key = ""
	last_result = {}
	apply_button.disabled = true
	ui.clear_plan()
	ui.message(info, "参数已修改；结束调整后统一计算。")

func _cancel_search():
	if not busy: return
	var cancelled_id = active_client_id
	request_serial += 1
	request.cancel_request()
	busy = false
	cancel_pending = true
	_record({"cancel_request":{"client_request_id":cancelled_id}})
	if cancel_request.request(service_url.get_base_dir()+"/cancel",["Content-Type: application/json"],HTTPClient.METHOD_POST,JSON.stringify({"session":session_id,"client_request_id":cancelled_id})) != OK: cancel_pending = false

func _recalculate():
	if executing:
		ui.message(info, "等待当前动作完成，再重新计算。")
		force_next_search = true
		continuation_hint = false
		return
	if busy and pending_key == _state_key(_snapshot()):
		ui.message(info, "当前局面已在计算，无需重复提交。")
		return
	if busy: _cancel_search()
	settings_ready_at = 0
	last_key = ""
	last_result = {}
	force_next_search = true
	continuation_hint = false
	_calculate()

func _poll_memory():
	if memory_busy: return
	memory_busy = true
	if memory_request.request(service_url.get_base_dir() + "/?game_pid=" + str(OS.get_process_id())) != OK: memory_busy = false

func _release_memory():
	if memory_busy or busy or executing: return
	_stop_execution("正在释放服务内存，保留本局观察记录……")
	memory_busy = true
	releasing_memory = true
	ui.release_button.disabled = true
	var err = memory_request.request(service_url.get_base_dir() + "/memory/release", [], HTTPClient.METHOD_POST, "")
	if err != OK:
		memory_busy = false
		releasing_memory = false
		ui.release_button.disabled = false

func _memory_completed(result, code, _headers, body):
	memory_busy = false
	releasing_memory = false
	ui.release_button.disabled = false
	if result != HTTPRequest.RESULT_SUCCESS or code != 200:
		ui.message(ui.memory_label, "服务内存：未连接")
		return
	var data = JSON.parse_string(body.get_string_from_utf8())
	if not data is Dictionary: return
	var memory = data.get("memory", data)
	var rss = memory.get("rss_mb")
	var game_rss = memory.get("game_rss_mb")
	ui.message(ui.memory_label, "服务 %s MB · 游戏 %s MB", [str(rss) if rss != null else "未知", str(game_rss) if game_rss != null else "未知"])
	ui.message(ui.memory_label, "真实进程驻留内存，不含显存；每秒更新，搜索中持续更新。", [], "tooltip_text")
	if memory.has("available_mb") and rss != null:
		var capacity = float(rss) + float(memory.available_mb)
		ui.memory_bar.value = 100.0 * float(rss) / maxf(1,capacity)
		ui.message(ui.memory_bar, "求解服务 %.1f MB / 当前可用空间 %.1f MB（进程占用 + 系统可用内存）", [float(rss),capacity], "tooltip_text")
		ui.system_bar.value = float(memory.system_percent)
		ui.message(ui.system_bar, "系统内存使用率 %s%% · 可用 %.1f GB", [memory.system_percent,float(memory.available_mb)/1024], "tooltip_text")
		ui.system_bar.modulate = Color("e89078") if ui.system_bar.value > 85 else Color("91c9b7")
	if data.get("search_active",false):
		ui.message(ui.status_label, "● 正在搜索 · %s 秒", [data.get("search_elapsed",0)])
	elif not executing:
		ui.message(ui.status_label, ["● 建议模式","● 正在执行本回合","● 单局自动 · 等待可操作局面"][execution_mode])
	if data.get("tracking_preserved", false): ui.message(info, "内存回收完成，本局公开信息已保留。")
