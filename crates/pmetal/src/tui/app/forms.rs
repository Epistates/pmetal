//! Every tab that runs a job from a form, reached through one trait.

use crate::tui::tabs::{BenchTab, FormTab, OllamaTab, ServeTab, Tab, ToolTab, TrainerTab};

/// The form tabs. Held apart from the rest of the app so drawing one can
/// borrow the dashboard's data at the same time.
pub struct Forms {
    pub training: TrainerTab,
    pub embed_train: TrainerTab,
    pub pretrain: TrainerTab,
    pub distillation: TrainerTab,
    pub rlkd: TrainerTab,
    pub grpo: TrainerTab,
    pub preference: TrainerTab,
    pub train_mtp: TrainerTab,
    pub train_draft: TrainerTab,
    pub train_diffusion: TrainerTab,
    pub train_tts: TrainerTab,
    pub train_asr: TrainerTab,
    pub tokenize: ToolTab,
    pub dflash: ToolTab,
    pub decide: ToolTab,
    pub serve: ServeTab,
    pub speak: ToolTab,
    pub transcribe: ToolTab,
    pub image: ToolTab,
    pub upscale: ToolTab,
    pub compose: ToolTab,
    pub video: ToolTab,
    pub vocode: ToolTab,
    pub fuse: ToolTab,
    pub quantize: ToolTab,
    pub imatrix: ToolTab,
    pub pack_experts: ToolTab,
    pub merge: ToolTab,
    pub verify: ToolTab,
    pub upload: ToolTab,
    pub bench: BenchTab,
    pub bench_workload: ToolTab,
    pub bench_corpus: ToolTab,
    pub bench_gen: ToolTab,
    pub bench_gdn: ToolTab,
    pub eval: ToolTab,
    pub ollama: OllamaTab,
    pub cluster_up: ToolTab,
}

impl Forms {
    pub fn new() -> Self {
        Self {
            training: TrainerTab::training(),
            embed_train: TrainerTab::embed_train(),
            pretrain: TrainerTab::pretrain(),
            distillation: TrainerTab::distillation(),
            rlkd: TrainerTab::rlkd(),
            grpo: TrainerTab::grpo(),
            preference: TrainerTab::preference(),
            train_mtp: TrainerTab::train_mtp(),
            train_draft: TrainerTab::train_draft(),
            train_diffusion: TrainerTab::train_diffusion(),
            train_tts: TrainerTab::train_tts(),
            train_asr: TrainerTab::train_asr(),
            tokenize: ToolTab::tokenize(),
            dflash: ToolTab::dflash(),
            decide: ToolTab::decide(),
            serve: ServeTab::new(),
            speak: ToolTab::speak(),
            transcribe: ToolTab::transcribe(),
            image: ToolTab::image(),
            upscale: ToolTab::upscale(),
            compose: ToolTab::compose(),
            video: ToolTab::video(),
            vocode: ToolTab::vocode(),
            fuse: ToolTab::fuse(),
            quantize: ToolTab::quantize(),
            imatrix: ToolTab::imatrix(),
            pack_experts: ToolTab::pack_experts(),
            merge: ToolTab::merge(),
            verify: ToolTab::verify(),
            upload: ToolTab::upload(),
            bench: BenchTab::new(),
            bench_workload: ToolTab::bench_workload(),
            bench_corpus: ToolTab::bench_corpus(),
            bench_gen: ToolTab::bench_gen(),
            bench_gdn: ToolTab::bench_gdn(),
            eval: ToolTab::eval(),
            ollama: OllamaTab::new(),
            cluster_up: ToolTab::cluster_up(),
        }
    }

    pub fn get(&self, tab: Tab) -> Option<&dyn FormTab> {
        Some(match tab {
            Tab::Training => &self.training,
            Tab::EmbedTrain => &self.embed_train,
            Tab::Pretrain => &self.pretrain,
            Tab::Distillation => &self.distillation,
            Tab::Rlkd => &self.rlkd,
            Tab::Grpo => &self.grpo,
            Tab::Preference => &self.preference,
            Tab::TrainMtp => &self.train_mtp,
            Tab::TrainDraft => &self.train_draft,
            Tab::TrainDiffusion => &self.train_diffusion,
            Tab::TrainTts => &self.train_tts,
            Tab::TrainAsr => &self.train_asr,
            Tab::Tokenize => &self.tokenize,
            Tab::Dflash => &self.dflash,
            Tab::Decide => &self.decide,
            Tab::Serve => &self.serve,
            Tab::Speak => &self.speak,
            Tab::Transcribe => &self.transcribe,
            Tab::Image => &self.image,
            Tab::Upscale => &self.upscale,
            Tab::Compose => &self.compose,
            Tab::Video => &self.video,
            Tab::Vocode => &self.vocode,
            Tab::Fuse => &self.fuse,
            Tab::Quantize => &self.quantize,
            Tab::Imatrix => &self.imatrix,
            Tab::PackExperts => &self.pack_experts,
            Tab::Merge => &self.merge,
            Tab::Verify => &self.verify,
            Tab::Upload => &self.upload,
            Tab::Bench => &self.bench,
            Tab::BenchWorkload => &self.bench_workload,
            Tab::BenchCorpus => &self.bench_corpus,
            Tab::BenchGen => &self.bench_gen,
            Tab::BenchGdn => &self.bench_gdn,
            Tab::Eval => &self.eval,
            Tab::Ollama => &self.ollama,
            Tab::ClusterUp => &self.cluster_up,
            Tab::Dashboard
            | Tab::Device
            | Tab::Models
            | Tab::Datasets
            | Tab::Inference
            | Tab::Jobs
            | Tab::Cluster
            | Tab::Plugins => {
                return None;
            }
        })
    }

    pub fn get_mut(&mut self, tab: Tab) -> Option<&mut dyn FormTab> {
        Some(match tab {
            Tab::Training => &mut self.training,
            Tab::EmbedTrain => &mut self.embed_train,
            Tab::Pretrain => &mut self.pretrain,
            Tab::Distillation => &mut self.distillation,
            Tab::Rlkd => &mut self.rlkd,
            Tab::Grpo => &mut self.grpo,
            Tab::Preference => &mut self.preference,
            Tab::TrainMtp => &mut self.train_mtp,
            Tab::TrainDraft => &mut self.train_draft,
            Tab::TrainDiffusion => &mut self.train_diffusion,
            Tab::TrainTts => &mut self.train_tts,
            Tab::TrainAsr => &mut self.train_asr,
            Tab::Tokenize => &mut self.tokenize,
            Tab::Dflash => &mut self.dflash,
            Tab::Decide => &mut self.decide,
            Tab::Serve => &mut self.serve,
            Tab::Speak => &mut self.speak,
            Tab::Transcribe => &mut self.transcribe,
            Tab::Image => &mut self.image,
            Tab::Upscale => &mut self.upscale,
            Tab::Compose => &mut self.compose,
            Tab::Video => &mut self.video,
            Tab::Vocode => &mut self.vocode,
            Tab::Fuse => &mut self.fuse,
            Tab::Quantize => &mut self.quantize,
            Tab::Imatrix => &mut self.imatrix,
            Tab::PackExperts => &mut self.pack_experts,
            Tab::Merge => &mut self.merge,
            Tab::Verify => &mut self.verify,
            Tab::Upload => &mut self.upload,
            Tab::Bench => &mut self.bench,
            Tab::BenchWorkload => &mut self.bench_workload,
            Tab::BenchCorpus => &mut self.bench_corpus,
            Tab::BenchGen => &mut self.bench_gen,
            Tab::BenchGdn => &mut self.bench_gdn,
            Tab::Eval => &mut self.eval,
            Tab::Ollama => &mut self.ollama,
            Tab::ClusterUp => &mut self.cluster_up,
            Tab::Dashboard
            | Tab::Device
            | Tab::Models
            | Tab::Datasets
            | Tab::Inference
            | Tab::Jobs
            | Tab::Cluster
            | Tab::Plugins => {
                return None;
            }
        })
    }

    pub fn each(&self) -> impl Iterator<Item = (Tab, &dyn FormTab)> {
        Tab::ALL
            .iter()
            .filter_map(|&tab| self.get(tab).map(|form| (tab, form)))
    }

    pub fn for_each_mut(&mut self, mut visit: impl FnMut(Tab, &mut dyn FormTab)) {
        for &tab in Tab::ALL {
            if let Some(form) = self.get_mut(tab) {
                visit(tab, form);
            }
        }
    }
}

impl Default for Forms {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_form_tab_is_reachable_and_the_others_are_not() {
        let mut forms = Forms::new();
        for &tab in Tab::ALL {
            assert_eq!(forms.get(tab).is_some(), tab.is_form(), "{tab}");
            assert_eq!(forms.get_mut(tab).is_some(), tab.is_form(), "{tab}");
        }
        assert_eq!(
            forms.each().count(),
            Tab::ALL.iter().filter(|t| t.is_form()).count()
        );
    }
}
