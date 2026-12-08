//! Logical pipeline hooks (`PreRoute`, `PreExec`, `PostExec`, `PostVerify`, `OnFallback`)
//! and ordered `TdpProvider` failover chain (eliminates single points of failure).

use crate::frame::{ColumnarResult, CoverageStatus, TdpFrame};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HookStage {
    PreRoute,
    PreExec,
    PostExec,
    PostVerify,
    OnFallback,
}

#[derive(Clone, Debug)]
pub enum HookAction {
    Continue,
    ShortCircuit(ColumnarResult),
}

pub trait PipelineHook: Send + Sync {
    fn name(&self) -> &str;
    fn on_pre_route(&self, _frame: &mut TdpFrame<'_>) -> HookAction {
        HookAction::Continue
    }
    fn on_post_exec(&self, _frame: &TdpFrame<'_>, _result: &mut ColumnarResult) {}
    fn on_fallback(&self, _from_provider: &str, _to_provider: &str, _reason: &str) {}
}

pub trait TdpProvider: Send + Sync {
    fn id(&self) -> &str;
    fn supports(&self, frame: &TdpFrame<'_>) -> bool;
    fn execute(&self, frame: &TdpFrame<'_>) -> Result<ColumnarResult, String>;
}

pub struct ProviderChain {
    providers: Vec<Arc<dyn TdpProvider>>,
    hooks: Vec<Arc<dyn PipelineHook>>,
}

impl Default for ProviderChain {
    fn default() -> Self {
        Self::new()
    }
}

impl ProviderChain {
    pub fn new() -> Self {
        Self {
            providers: Vec::new(),
            hooks: Vec::new(),
        }
    }

    pub fn add_provider(&mut self, p: Arc<dyn TdpProvider>) {
        self.providers.push(p);
    }

    pub fn add_hook(&mut self, h: Arc<dyn PipelineHook>) {
        self.hooks.push(h);
    }

    pub fn provider_ids(&self) -> Vec<String> {
        self.providers.iter().map(|p| p.id().to_string()).collect()
    }

    pub fn run(&self, mut frame: TdpFrame<'_>) -> ColumnarResult {
        for hook in &self.hooks {
            if let HookAction::ShortCircuit(mut res) = hook.on_pre_route(&mut frame) {
                for h2 in &self.hooks {
                    h2.on_post_exec(&frame, &mut res);
                }
                return res;
            }
        }

        let t0 = Instant::now();
        let mut last_err: Option<String> = None;
        let mut prev_provider: Option<String> = None;

        for p in &self.providers {
            if !p.supports(&frame) {
                continue;
            }
            if let (Some(prev), Some(reason)) = (&prev_provider, &last_err) {
                for hook in &self.hooks {
                    hook.on_fallback(prev, p.id(), reason);
                }
            }
            match p.execute(&frame) {
                Ok(mut res) => {
                    for hook in &self.hooks {
                        hook.on_post_exec(&frame, &mut res);
                    }
                    // If the provider returned a hard infrastructure error and there is a fallback, try next.
                    if res.status == CoverageStatus::Error && res.recovery_hints.is_empty() {
                        prev_provider = Some(p.id().to_string());
                        last_err = res.error_message.clone();
                        continue;
                    }
                    return res;
                }
                Err(e) => {
                    prev_provider = Some(p.id().to_string());
                    last_err = Some(e);
                }
            }
        }

        ColumnarResult::error(
            frame.request_id,
            prev_provider.unwrap_or_else(|| "none".into()),
            t0.elapsed().as_millis() as u64,
            last_err.unwrap_or_else(|| "no TDP provider available for this operation".into()),
        )
    }
}
