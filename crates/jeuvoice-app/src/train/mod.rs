//! The Train tab: from clips to a Kaggle run, step by step.
//!
//! Step 1 (data) lives in [`data_step`]; steps 2 (model) and 3 (target) in
//! [`model_step`] and [`target_step`]; step 4 (run) comes in a later task.

pub mod board;
pub mod bundle;
pub mod checkpoints;
pub mod data_step;
pub mod local_prep;
pub mod model_step;
pub mod recipe_page;
pub mod run;
pub mod run_step;
pub mod state;
pub mod target_step;

#[cfg(test)]
mod tests;

use rune::tok::{space, type_};
use rune::{El, col, row, text};

use crate::state::App;
use crate::train::state::training_root;

/// The whole Train tab: a header, then the tile board or one open tile.
pub fn view(s: &App) -> El {
    let p = crate::style::palette();
    let adapters = model_step::known_adapters(
        &s.voice.presets,
        s.settings.local_adapter_dir.as_deref(),
        &training_root(),
    );
    let header = row()
        .w_full()
        .center_y()
        .gap(space::S2)
        .child(text(crate::i18n::tr!("Training", "Eğitim")).font(type_::TITLE).color(p.text).grow(1.0).min_w(0.0))
        .child(crate::style::button_kind(
            "train-recipe-open",
            crate::i18n::tr!("How tr2 was made", "tr2 nasıl yapıldı"),
            crate::style::ButtonKind::Quiet,
            true,
            |s, _| s.train.show_recipe = Some("tr2".into()),
        ))
        .child(crate::style::button_kind(
            "train-recipe-open-tr3",
            crate::i18n::tr!("How tr3 was made", "tr3 nasıl yapıldı"),
            crate::style::ButtonKind::Quiet,
            true,
            |s, _| s.train.show_recipe = Some("tr3".into()),
        ));
    let content = match s.train.show_recipe.as_deref().and_then(recipe_page::recipe) {
        Some(recipe) => crate::style::glass(
            col()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .padding(space::S3)
                .scroll(rune::ScrollSpec { stick_bottom: false })
                .child(recipe_page::view(&recipe)),
        ),
        None => match s.train.open_tile {
            None => board::board(&s.train),
            Some(tile) => board::open_layout(s, tile, &adapters),
        },
    };
    // A drop anywhere on the page adds clips and shows the Data tile.
    col()
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .gap(space::S3)
        .padding(space::S3)
        .child(header)
        .child(content)
        .on_drop_files(|s: &mut App, files, _| s.train.add_files(files))
        .accepts_extensions(&crate::transcribe_tab::MEDIA)
}
