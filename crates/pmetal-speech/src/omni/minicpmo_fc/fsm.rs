use super::*;

/// Actor responsible for emitting a symbol in the FSM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FcActor {
    /// Emitted by the language model.
    Model,
    /// Force-fed by the duplex runtime framework.
    Framework,
}

/// Current track of the duplex unit state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FcTrack {
    /// Structural frame marker or prefill block.
    Frame,
    /// Inside `<ai_spoken_slot>...</ai_spoken_slot>`.
    Spoken,
    /// Inside `<ai_non_spoken_slot>...</ai_non_spoken_slot>`.
    NonSpoken,
}

/// High-level phase of the dual-slot `FcDuplex` protocol FSM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FcPhase {
    /// Waiting for system prompt prefill.
    BeforeSystem,
    /// Between TDM units (ready for `<unit>` or session end).
    BetweenUnits,
    /// Inside `<unit>`, waiting for unit prefill.
    UnitOpen,
    /// Unit prefill complete, waiting for `<ai_spoken_slot>`.
    Prefilled,
    /// Decoding inside `<ai_spoken_slot>`.
    Spoken,
    /// Spoken slot finished, waiting for `</ai_spoken_slot>`.
    SpokenDone,
    /// Spoken slot closed, waiting for `<ai_non_spoken_slot>`.
    SpokenClosed,
    /// Decoding inside `<ai_non_spoken_slot>`.
    NonSpoken,
    /// Non-spoken slot finished, waiting for `</ai_non_spoken_slot>`.
    NonSpokenDone,
    /// Non-spoken slot closed, waiting for `</unit>`.
    NonSpokenClosed,
    /// Session ended.
    Ended,
}

/// Sub-state inside `<ai_spoken_slot>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpokenStep {
    /// Position 0 decision step (`<|listen|>` / `<|speak|>` / legacy `<|tts_pad|>`).
    First,
    /// Immediately after `<|speak|>` before any ordinary text token.
    SpeakNoText,
    /// After emitting at least one ordinary spoken token.
    SpeakText,
    /// Immediately after `<|spoken_turn_eos|>`.
    AfterTurnEos,
    /// Immediately after `<|tts_pad|>` (revised protocol).
    AfterPad,
}

/// Active `<think>` or `<tool_call>` wrapper in `<ai_non_spoken_slot>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FcWrapper {
    /// `<think>...</think>`
    Think,
    /// `<tool_call>...</tool_call>`
    ToolCall,
}

/// `<|tts_pad|>` placement rules matching `FsmConfig.tts_pad_protocol`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TtsPadProtocol {
    /// Revised protocol: `<|tts_pad|>` follows `<|speak|>` only during an open turn.
    #[default]
    Revised,
    /// Legacy protocol: `<|tts_pad|>` appears directly at decision step 0 of an open turn.
    Legacy,
}

/// FSM alphabet symbol: either a concrete protocol special token or an abstract class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FcSymbol {
    /// Concrete control token.
    Key(FcSpecialTokenKey),
    /// Any ordinary vocabulary token.
    Ordinary,
    /// Framework system prefill marker.
    SystemPrefill,
    /// Framework unit prefill marker.
    UnitPrefill,
    /// Framework session end marker.
    SessionEnd,
}

/// Legal next symbols returned by [`FcProtocolFsm::options`].
#[derive(Debug, Clone)]
pub struct FcStepOptions {
    /// Current track.
    pub track: FcTrack,
    /// Symbols legal for the model to emit.
    pub model: HashSet<FcSymbol>,
    /// Symbols legal for the framework to force-feed.
    pub framework: HashSet<FcSymbol>,
}

impl FcStepOptions {
    /// Return the unique forced `(symbol, actor)` when only one transition exists
    /// and it is not the broad `Ordinary` class.
    pub fn forced(&self) -> Option<(FcSymbol, FcActor)> {
        if self.model.len() + self.framework.len() != 1 {
            return None;
        }
        if let Some(&sym) = self.model.iter().next() {
            return (sym != FcSymbol::Ordinary).then_some((sym, FcActor::Model));
        }
        self.framework
            .iter()
            .next()
            .map(|&sym| (sym, FcActor::Framework))
    }

    pub(super) fn allows(&self, sym: FcSymbol, actor: Option<FcActor>) -> bool {
        match actor {
            Some(FcActor::Model) => self.model.contains(&sym),
            Some(FcActor::Framework) => self.framework.contains(&sym),
            None => self.model.contains(&sym) || self.framework.contains(&sym),
        }
    }
}

/// Configuration of [`FcProtocolFsm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FcFsmConfig {
    /// Allow opening another `<think>`/`<tool_call>` wrapper in the same non-spoken slot.
    pub allow_multi_wrapper_per_slot: bool,
    /// `<|tts_pad|>` placement rules.
    pub tts_pad_protocol: TtsPadProtocol,
}

impl Default for FcFsmConfig {
    fn default() -> Self {
        Self {
            allow_multi_wrapper_per_slot: true,
            tts_pad_protocol: TtsPadProtocol::Revised,
        }
    }
}

/// Exact Rust port of `fc_protocol.ProtocolFsm` for dual-slot constrained decoding.
#[derive(Debug, Clone)]
pub struct FcProtocolFsm {
    config: FcFsmConfig,
    phase: FcPhase,
    unit_index: i64,
    turn_open: bool,
    wrapper: Option<FcWrapper>,
    wrapper_payload: usize,
    eos_owed: bool,
    spoken: SpokenStep,
    turn_open_at_slot_start: bool,
    ns_first: bool,
    ns_cur: Option<FcWrapper>,
    ns_closed: usize,
    ns_n_decode: usize,
}

impl FcProtocolFsm {
    /// Construct a fresh FSM starting in [`FcPhase::BeforeSystem`].
    pub fn new(config: FcFsmConfig) -> Self {
        Self {
            config,
            phase: FcPhase::BeforeSystem,
            unit_index: -1,
            turn_open: false,
            wrapper: None,
            wrapper_payload: 0,
            eos_owed: false,
            spoken: SpokenStep::First,
            turn_open_at_slot_start: false,
            ns_first: true,
            ns_cur: None,
            ns_closed: 0,
            ns_n_decode: 0,
        }
    }

    /// Current FSM phase.
    pub fn phase(&self) -> FcPhase {
        self.phase
    }

    /// Active cross-unit non-spoken wrapper, if one is currently open.
    pub fn active_wrapper(&self) -> Option<FcWrapper> {
        self.ns_cur.or(self.wrapper)
    }

    /// Whether the session may legally terminate right now.
    pub fn can_end_session(&self) -> bool {
        self.phase == FcPhase::BetweenUnits && self.wrapper.is_none() && self.unit_index >= 0
    }

    /// Compute the exact set of legal next symbols.
    pub fn options(&self) -> FcStepOptions {
        use FcSpecialTokenKey as K;
        let frame = |sym: FcSymbol| {
            let mut framework = HashSet::new();
            framework.insert(sym);
            FcStepOptions {
                track: FcTrack::Frame,
                model: HashSet::new(),
                framework,
            }
        };
        match self.phase {
            FcPhase::BeforeSystem => frame(FcSymbol::SystemPrefill),
            FcPhase::BetweenUnits => frame(FcSymbol::Key(K::UnitStart)),
            FcPhase::UnitOpen => frame(FcSymbol::UnitPrefill),
            FcPhase::Prefilled => frame(FcSymbol::Key(K::AiSpokenSlotStart)),
            FcPhase::SpokenDone => frame(FcSymbol::Key(K::AiSpokenSlotEnd)),
            FcPhase::SpokenClosed => frame(FcSymbol::Key(K::AiNonSpokenSlotStart)),
            FcPhase::NonSpokenDone => frame(FcSymbol::Key(K::AiNonSpokenSlotEnd)),
            FcPhase::NonSpokenClosed => frame(FcSymbol::Key(K::UnitEnd)),
            FcPhase::Ended => FcStepOptions {
                track: FcTrack::Frame,
                model: HashSet::new(),
                framework: HashSet::new(),
            },
            FcPhase::Spoken => {
                let mut model = HashSet::new();
                let legacy = self.config.tts_pad_protocol == TtsPadProtocol::Legacy;
                match self.spoken {
                    SpokenStep::First => {
                        if self.turn_open {
                            model.insert(FcSymbol::Key(K::Speak));
                            if legacy {
                                model.insert(FcSymbol::Key(K::TtsPad));
                            }
                        } else {
                            model.insert(FcSymbol::Key(K::Listen));
                            model.insert(FcSymbol::Key(K::Speak));
                        }
                    }
                    SpokenStep::SpeakNoText => {
                        model.insert(FcSymbol::Ordinary);
                        model.insert(FcSymbol::Key(K::SpokenTurnEos));
                        if !legacy && self.turn_open_at_slot_start {
                            model.insert(FcSymbol::Key(K::TtsPad));
                        }
                    }
                    SpokenStep::SpeakText => {
                        model.insert(FcSymbol::Ordinary);
                        model.insert(FcSymbol::Key(K::SpokenTurnEos));
                        model.insert(FcSymbol::Key(K::SpokenSlotEos));
                    }
                    SpokenStep::AfterPad | SpokenStep::AfterTurnEos => {
                        model.insert(FcSymbol::Key(K::SpokenSlotEos));
                    }
                }
                FcStepOptions {
                    track: FcTrack::Spoken,
                    model,
                    framework: HashSet::new(),
                }
            }
            FcPhase::NonSpoken => {
                let mut model = HashSet::new();
                let mut framework = HashSet::new();
                if self.ns_n_decode >= 1 {
                    framework.insert(FcSymbol::Key(K::NonSpokenBudgetReached));
                }
                if let Some(cur) = self.ns_cur {
                    model.insert(FcSymbol::Ordinary);
                    // Forbid closing an empty <tool_call></tool_call>.
                    if !(cur == FcWrapper::ToolCall && self.wrapper_payload == 0) {
                        let closer = match cur {
                            FcWrapper::Think => K::ThinkEnd,
                            FcWrapper::ToolCall => K::ToolCallEnd,
                        };
                        model.insert(FcSymbol::Key(closer));
                    }
                } else if self.ns_first && !self.eos_owed {
                    model.insert(FcSymbol::Key(K::NoAction));
                    model.insert(FcSymbol::Key(K::ThinkStart));
                    model.insert(FcSymbol::Key(K::ToolCallStart));
                } else {
                    model.insert(FcSymbol::Key(K::NonSpokenEos));
                    if self.config.allow_multi_wrapper_per_slot {
                        model.insert(FcSymbol::Key(K::ThinkStart));
                        model.insert(FcSymbol::Key(K::ToolCallStart));
                    }
                }
                FcStepOptions {
                    track: FcTrack::NonSpoken,
                    model,
                    framework,
                }
            }
        }
    }

    /// Advance the FSM by one symbol, returning a protocol error if illegal.
    pub fn advance(&mut self, symbol: FcSymbol, actor: Option<FcActor>) -> Result<()> {
        use FcSpecialTokenKey as K;
        if symbol == FcSymbol::SessionEnd {
            if !self.can_end_session() {
                return Err(SpeechError::Config(format!(
                    "cannot end FcDuplex session in phase {:?}",
                    self.phase
                )));
            }
            self.phase = FcPhase::Ended;
            return Ok(());
        }
        let opts = self.options();
        if !opts.allows(symbol, actor) {
            return Err(SpeechError::Config(format!(
                "FcProtocolFsm violation in phase {:?}: disallowed symbol {symbol:?}",
                self.phase
            )));
        }
        match self.phase {
            FcPhase::BeforeSystem => self.phase = FcPhase::BetweenUnits,
            FcPhase::BetweenUnits => {
                self.unit_index += 1;
                self.phase = FcPhase::UnitOpen;
            }
            FcPhase::UnitOpen => self.phase = FcPhase::Prefilled,
            FcPhase::Prefilled => {
                self.spoken = SpokenStep::First;
                self.turn_open_at_slot_start = self.turn_open;
                self.phase = FcPhase::Spoken;
            }
            FcPhase::SpokenDone => self.phase = FcPhase::SpokenClosed,
            FcPhase::SpokenClosed => {
                self.ns_first = true;
                self.ns_cur = self.wrapper;
                self.ns_closed = 0;
                self.ns_n_decode = 0;
                self.phase = FcPhase::NonSpoken;
            }
            FcPhase::NonSpokenDone => self.phase = FcPhase::NonSpokenClosed,
            FcPhase::NonSpokenClosed => self.phase = FcPhase::BetweenUnits,
            FcPhase::Ended => {}
            FcPhase::Spoken => match symbol {
                FcSymbol::Key(K::TtsPad)
                    if self.config.tts_pad_protocol != TtsPadProtocol::Legacy =>
                {
                    self.spoken = SpokenStep::AfterPad;
                }
                FcSymbol::Key(K::Listen)
                | FcSymbol::Key(K::TtsPad)
                | FcSymbol::Key(K::SpokenSlotEos) => {
                    self.phase = FcPhase::SpokenDone;
                }
                FcSymbol::Key(K::Speak) => {
                    self.turn_open = true;
                    self.spoken = SpokenStep::SpeakNoText;
                }
                FcSymbol::Ordinary => {
                    self.spoken = SpokenStep::SpeakText;
                }
                FcSymbol::Key(K::SpokenTurnEos) => {
                    self.turn_open = false;
                    self.spoken = SpokenStep::AfterTurnEos;
                }
                _ => {}
            },
            FcPhase::NonSpoken => {
                if symbol == FcSymbol::Key(K::NonSpokenBudgetReached) {
                    self.wrapper = self.ns_cur;
                    self.eos_owed = self.ns_cur.is_none();
                    if self.ns_cur.is_none() {
                        self.wrapper_payload = 0;
                    }
                    self.phase = FcPhase::NonSpokenDone;
                    return Ok(());
                }
                self.ns_first = false;
                self.ns_n_decode += 1;
                match symbol {
                    FcSymbol::Key(K::NoAction) | FcSymbol::Key(K::NonSpokenEos) => {
                        self.wrapper = None;
                        self.wrapper_payload = 0;
                        self.eos_owed = false;
                        self.phase = FcPhase::NonSpokenDone;
                    }
                    FcSymbol::Key(K::ThinkStart) => {
                        self.ns_cur = Some(FcWrapper::Think);
                        self.wrapper_payload = 0;
                        self.eos_owed = false;
                    }
                    FcSymbol::Key(K::ToolCallStart) => {
                        self.ns_cur = Some(FcWrapper::ToolCall);
                        self.wrapper_payload = 0;
                        self.eos_owed = false;
                    }
                    FcSymbol::Key(K::ThinkEnd) | FcSymbol::Key(K::ToolCallEnd) => {
                        self.ns_cur = None;
                        self.ns_closed += 1;
                        self.wrapper = None;
                        self.wrapper_payload = 0;
                        self.eos_owed = false;
                    }
                    FcSymbol::Ordinary => {
                        self.wrapper_payload += 1;
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }
}

/// Incremental constrained decoder wrapping [`FcProtocolFsm`] and [`FcTokenRegistry`].
#[derive(Debug, Clone)]
pub struct FcConstrainedDecoder {
    /// Active protocol FSM.
    pub fsm: FcProtocolFsm,
    registry: FcTokenRegistry,
    unit_start_id: u32,
    spoken_start_id: u32,
    pos: usize,
    system_done: bool,
    in_unit_prefill: bool,
    /// Total forced model tokens short-circuited.
    pub forced_steps: usize,
    /// Total logit masking steps applied.
    pub masked_steps: usize,
}

impl FcConstrainedDecoder {
    /// Create a constrained decoder for the given registry and FSM configuration.
    pub fn new(registry: FcTokenRegistry, config: FcFsmConfig) -> Result<Self> {
        let unit_start_id = registry.id(FcSpecialTokenKey::UnitStart)?;
        let spoken_start_id = registry.id(FcSpecialTokenKey::AiSpokenSlotStart)?;
        Ok(Self {
            fsm: FcProtocolFsm::new(config),
            registry,
            unit_start_id,
            spoken_start_id,
            pos: 0,
            system_done: false,
            in_unit_prefill: false,
            forced_steps: 0,
            masked_steps: 0,
        })
    }

    pub(super) fn sync(&mut self, output_ids: &[u32]) -> Result<()> {
        while self.pos < output_ids.len() {
            let tid = output_ids[self.pos];
            if !self.system_done {
                if tid != self.unit_start_id {
                    self.pos += 1;
                    continue;
                }
                self.fsm.advance(FcSymbol::SystemPrefill, None)?;
                self.system_done = true;
            }
            if self.in_unit_prefill {
                if tid != self.spoken_start_id {
                    self.pos += 1;
                    continue;
                }
                self.fsm.advance(FcSymbol::UnitPrefill, None)?;
                self.in_unit_prefill = false;
            }
            let sym = if let Some(k) = self.registry.key_of(tid) {
                FcSymbol::Key(k)
            } else if self.registry.is_ordinary_token_id(tid) {
                FcSymbol::Ordinary
            } else {
                return Err(SpeechError::Config(format!(
                    "encountered unknown control token ID {tid} outside FcDuplex protocol"
                )));
            };
            self.fsm.advance(sym, None)?;
            self.pos += 1;
            if tid == self.unit_start_id {
                self.in_unit_prefill = true;
            }
        }
        Ok(())
    }

    /// Synchronize against `output_ids` and constrain `logits` in place.
    ///
    /// Returns `Ok(Some(forced_token_id))` when the FSM allows exactly one model
    /// token, or `Ok(None)` after setting disallowed logits to `-inf`.
    pub fn step(&mut self, output_ids: &[u32], logits: &mut [f32]) -> Result<Option<u32>> {
        self.sync(output_ids)?;
        let opts = self.fsm.options();
        if let Some((FcSymbol::Key(key), FcActor::Model)) = opts.forced() {
            self.forced_steps += 1;
            return Ok(Some(self.registry.id(key)?));
        }
        if opts.model.is_empty() {
            return Err(SpeechError::Config(format!(
                "FcConstrainedDecoder has no model-selectable token in phase {:?}",
                self.fsm.phase()
            )));
        }
        let allow_ordinary = opts.model.contains(&FcSymbol::Ordinary);
        let allowed_ids: HashSet<u32> = opts
            .model
            .iter()
            .filter_map(|sym| match sym {
                FcSymbol::Key(k) => self.registry.id(*k).ok(),
                _ => None,
            })
            .collect();
        for (idx, val) in logits.iter_mut().enumerate() {
            let tid = idx as u32;
            let ok = allowed_ids.contains(&tid)
                || (allow_ordinary && self.registry.is_ordinary_token_id(tid));
            if !ok {
                *val = f32::NEG_INFINITY;
            }
        }
        self.masked_steps += 1;
        Ok(None)
    }
}

// ---------------------------------------------------------------------------
// Dual-Slot `FcDuplexSession` (`cap_fc_duplex.py`)
// ---------------------------------------------------------------------------
