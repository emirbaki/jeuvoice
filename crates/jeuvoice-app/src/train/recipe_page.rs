//! The recipe pages: how tr2 and tr3 were made, and "Train like ...".
//!
//! A recipe (`assets/recipes/tr2.json`, `assets/recipes/tr3.json`) names every source with
//! its weight, license and note, the base model and the run settings. `Copy recipe` puts the
//! JSON on the clipboard; "Train like ..." fills the data step from it.

use jeuvoice_core::train::Recipe;
use rune::tok::{space, type_};
use rune::{El, col, row, text};

use crate::i18n::{tr, trf};
use crate::transcribe_tab::{button, section};

/// The shipped tr2 recipe. Panics only when the asset itself breaks.
pub fn tr2_recipe() -> Recipe {
    serde_json::from_str(include_str!("../../../../assets/recipes/tr2.json")).expect("the shipped tr2 recipe parses")
}

/// The shipped tr3 recipe: the tr2 mix plus the new narrator folder, 10,000 steps.
pub fn tr3_recipe() -> Recipe {
    serde_json::from_str(include_str!("../../../../assets/recipes/tr3.json")).expect("the shipped tr3 recipe parses")
}

/// Every shipped recipe, oldest first.
pub fn recipes() -> [Recipe; 2] {
    [tr2_recipe(), tr3_recipe()]
}

/// The recipe named `name`, or `None` for a name no asset has.
pub fn recipe(name: &str) -> Option<Recipe> {
    recipes().into_iter().find(|r| r.name == name)
}

/// The recipe JSON of `name`, or `None`.
fn recipe_json(name: &str) -> Option<&'static str> {
    match name {
        "tr2" => Some(include_str!("../../../../assets/recipes/tr2.json")),
        "tr3" => Some(include_str!("../../../../assets/recipes/tr3.json")),
        _ => None,
    }
}

/// Copy the recipe JSON of `name` to the OS clipboard.
pub fn copy_recipe(name: &str) -> Result<(), String> {
    let text = recipe_json(name).ok_or_else(|| tr!("This recipe is not in the app.", "Bu tarif uygulamada yok.").to_string())?;
    arboard::Clipboard::new()
        .and_then(|mut cb| cb.set_text(text))
        .map_err(|_| tr!("The clipboard could not be written.", "Pano yazılamadı.").to_string())
}

pub fn view(recipe: &Recipe) -> El {
    let t = crate::style::theme();
    let name = recipe.name.clone();
    let mut page = col().w_full().gap(space::S2);
    page = page.child(
        row()
            .w_full()
            .gap(space::S2)
            .child(
                text(tr!("How {} was made", "{} nasıl yapıldı", recipe.name).as_str())
                    .font(type_::TITLE)
                    .color(t.text)
                    .grow(1.0)
                    .min_w(0.0),
            )
            .child(button("train-recipe-close", tr!("Close", "Kapat"), true, |s, _| s.train.show_recipe = None)),
    );
    page = page.child(text(recipe.notes.as_str()).key("train-recipe-notes").font(type_::BODY).color(t.text).wrap());
    page = page.child(
        text(tr!("Base model: {}", "Temel model: {}", recipe.base_model).as_str())
            .key("train-recipe-base")
            .font(type_::LABEL)
            .color(t.text_secondary)
            .wrap(),
    );
    let st = &recipe.settings;
    page = page.child(
        text(
            tr!(
                "Steps {} · LoRA r {} alpha {} · batch {} · save every {} · lr {}",
                "Adım {} · LoRA r {} alpha {} · toplu {} · her {} adımda kayıt · lr {}",
                st.steps,
                st.lora_r,
                st.lora_alpha,
                st.batch_tokens,
                st.save_steps,
                st.learning_rate
            )
            .as_str(),
        )
        .key("train-recipe-settings")
        .font(type_::LABEL)
        .color(t.text_secondary)
        .wrap(),
    );
    let mut list = col().w_full().gap(space::S1);
    // The recipe sources come from a const asset and never change order, so the index is a
    // stable key here.
    for (i, src) in recipe.sources.iter().enumerate() {
        let mut card = col().w_full().gap(space::S1).padding(space::S2).radius(10.0).fill(t.card);
        card = card.child(
            text(format!("{} · ×{}", src.name, src.weight).as_str())
                .key(format!("train-recipe-source-{i}"))
                .font(type_::BODY)
                .color(t.text),
        );
        if let Some(license) = &src.license {
            card = card.child(
                text(trf!("License: {license}", "Lisans: {license}").as_str())
                    .key(format!("train-recipe-license-{i}"))
                    .font(type_::LABEL)
                    .color(t.text_secondary),
            );
        }
        if let Some(note) = &src.note {
            card = card.child(text(note.as_str()).font(type_::LABEL).color(t.text_secondary).wrap());
        }
        list = list.child(card);
    }
    page = page.child(section(tr!("Sources", "Kaynaklar"))).child(list);
    let copy_name = name.clone();
    let train_name = name.clone();
    let train_label = tr!("Train like {}", "{} gibi eğit", name);
    page = page.child(
        row()
            .gap(space::S2)
            .child(button("train-recipe-copy", tr!("Copy recipe", "Tarifi kopyala"), true, move |s, _| match copy_recipe(&copy_name) {
                Ok(()) => s.train.notice = Some(tr!("Copied the recipe.", "Tarif kopyalandı.").into()),
                Err(e) => s.train.notice = Some(e),
            }))
            .child(button("train-like-recipe", train_label.as_str(), true, move |s, _| s.train.train_like(&train_name))),
    );
    col().w_full().gap(space::S2).padding(space::S2).radius(10.0).fill(t.card).child(page)
}

/// The source rows of unpointed local recipe sources say this.
pub fn local_prompt() -> &'static str {
    tr!("Add this folder from your own disk.", "Bu klasörü kendi diskinizden ekleyin.")
}
