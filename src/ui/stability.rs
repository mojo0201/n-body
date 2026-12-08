//! Stability window: adjacent-planet period ratios, resonances and Hill spacing.

use egui::RichText;

use super::*;
use crate::physics::{self as ph, Bodies, BodyKind};
use crate::theme::theme;

/// Pair-stability table for the selected star's system.
pub(super) fn stability_window(ctx: &egui::Context, st: &mut UiState, view: &ViewInfo, b: &Bodies) {
    let mut open = st.show_stability;
    let star = view
        .selected
        .and_then(|id| b.index_of_id(id))
        .filter(|&i| b.kind[i] == BodyKind::Star)
        .or_else(|| ph::primary_index(b));
    // The window redraws every frame. `system_members` scans all bodies and
    // `system_stability` sorts the planets, so rebuild the table at the stats
    // cadence (250 ms) rather than at frame rate.
    let pairs = match star {
        Some(s) => {
            let fresh = st.stability_time.elapsed() < Duration::from_millis(250)
                && matches!(&st.stability_cache, Some((id, n, _)) if *id == b.id[s] && *n == b.len());
            if fresh {
                st.stability_cache.as_ref().unwrap().2.clone()
            } else {
                let members = super::system_members(b, s);
                let pairs = ph::system_stability(b, s, &members);
                st.stability_cache = Some((b.id[s], b.len(), pairs.clone()));
                st.stability_time = Instant::now();
                pairs
            }
        }
        None => Vec::new(),
    };
    egui::Window::new("Stability")
        .open(&mut open)
        .default_pos(WIN_STABILITY)
        .default_width(520.0)
        .resizable(true)
        .show(ctx, |ui| {
            let Some(s) = star else {
                ui.label(
                    RichText::new("Select a star (click it, or N / P).")
                        .color(theme().colors.dim()),
                );
                return;
            };
            ui.label(
                RichText::new(format!("{} · {} planets", ph::tag(b, s), pairs.len() + 1))
                    .strong(),
            );
            ui.label(
                RichText::new(
                    "Adjacent planets by semi-major axis. ΔHill is the separation in mutual Hill radii; 8 is the spawner's conservative stability limit.",
                )
                .small()
                .color(theme().colors.dim()),
            );
            if pairs.is_empty() {
                ui.label(
                    RichText::new("Fewer than two bound planets in this system.")
                        .small()
                        .color(theme().colors.dim()),
                );
                return;
            }
            egui::ScrollArea::vertical()
                .max_height((ctx.content_rect().height() - 180.0).max(160.0))
                .show(ui, |ui| {
                    egui::Grid::new("stability_table")
                        .num_columns(7)
                        .spacing([10.0, 3.0])
                        .striped(true)
                        .show(ui, |ui| {
                            for (name, tip) in [
                                ("inner", "Inner planet of the pair."),
                                ("outer", "Outer planet of the pair."),
                                ("period ratio", "Outer period divided by inner period."),
                                ("nearest resonance", "Nearest p:q mean-motion resonance, with the period-ratio distance."),
                                ("ΔHill", "Separation in mutual Hill radii. Below about 8, the pair is dynamically crowded; below 3 it is likely to scatter."),
                                ("resonant angle", "p·λ_outer − q·λ_inner − (p−q)·ϖ_inner. A libration around a fixed value is the signature of a resonance; blank when the pair is not within 5 % of one."),
                                ("status", "Stable, tight or unstable, from the mutual-Hill separation."),
                            ] {
                                ui.label(
                                    RichText::new(name)
                                        .small()
                                        .color(theme().colors.dim()),
                                )
                                .on_hover_text(tip);
                            }
                            ui.end_row();
                            for p in &pairs {
                                ui.label(RichText::new(ph::tag(b, p.inner)).monospace());
                                ui.label(RichText::new(ph::tag(b, p.outer)).monospace());
                                ui.label(format!("{:.3}", p.period_ratio));
                                let res = match p.resonance {
                                    Some((a, c)) => format!(
                                        "{}:{} ({:.2} %)",
                                        a,
                                        c,
                                        if p.period_ratio.is_finite() {
                                            p.resonance_distance / p.period_ratio * 100.0
                                        } else {
                                            0.0
                                        }
                                    ),
                                    None => "—".to_string(),
                                };
                                ui.label(RichText::new(res).monospace());
                                ui.label(format!("{:.1}", p.hill_separation));
                                let angle = p
                                    .resonant_angle
                                    .map_or("—".to_string(), |a| format!("{:.1}°", a.to_degrees()));
                                ui.label(RichText::new(angle).monospace());
                                let col = match p.status {
                                    ph::StabilityStatus::Stable => theme().colors.good(),
                                    ph::StabilityStatus::Tight => theme().colors.accent(),
                                    ph::StabilityStatus::Unstable => theme().colors.warn(),
                                };
                                ui.label(RichText::new(p.status.label()).color(col));
                                ui.end_row();
                            }
                        });
                });
        });
    st.show_stability = open;
}
