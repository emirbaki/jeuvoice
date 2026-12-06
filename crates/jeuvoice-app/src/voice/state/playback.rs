//! The play bar and the playhead.

use super::*;

impl VoiceTab {
    /// What the play bar shows: Play, Pause or Resume.
    pub fn transport(&self) -> VoiceTransport {
        self.transport
    }

    /// How long the timeline runs, in seconds.
    pub fn duration(&self) -> f64 {
        self.timeline.as_ref().map_or(0.0, |t| t.duration)
    }

    /// Whether a timeline with sound is ready to play.
    pub fn can_play(&self) -> bool {
        self.timeline.as_ref().is_some_and(|t| !t.audio.samples.is_empty())
    }

    pub fn toggle_play(&mut self, player: &mut SharedPlayer) {
        if !self.can_play() {
            return;
        }
        if self.transport == VoiceTransport::Playing {
            if player.owner() == Some(PlayerOwner::Voice)
                && let Some(pb) = player.player(PlayerOwner::Voice)
            {
                pb.pause();
            }
            self.transport = VoiceTransport::Paused;
            return;
        }
        // Generate stores the timeline but does not load it into the shared
        // player. Take the player here too: Transcribe may still own it.
        if !self.timeline_in_player || player.owner() != Some(PlayerOwner::Voice) {
            let audio = self.timeline.as_ref().expect("checked above").audio.clone();
            player.load(PlayerOwner::Voice, audio);
            // A failed device leaves no playback; try again on the next press.
            self.timeline_in_player = player.player(PlayerOwner::Voice).is_some();
        }
        // From a stopped bar or the end, Play starts over; Resume keeps the place.
        let duration = self.duration();
        let at = if self.transport == VoiceTransport::Stopped || self.view.playhead >= duration - 0.01 {
            0.0
        } else {
            self.view.playhead
        };
        self.view.playhead = at;
        if let Some(pb) = player.player(PlayerOwner::Voice) {
            pb.seek(at);
            pb.play();
        } else if let Some(e) = player.take_error() {
            self.notice = Some(e);
        }
        // The bar follows the press even when the device is off or missing. A live
        // device corrects it in `follow_playback` when the sound stops.
        self.transport = VoiceTransport::Playing;
        self.was_playing = true;
        self.synced_playhead = at;
    }

    /// Stop the sound and put the playhead at the start of the timeline.
    pub fn stop(&mut self, player: &mut SharedPlayer) {
        if player.owner() == Some(PlayerOwner::Voice)
            && let Some(pb) = player.player(PlayerOwner::Voice)
        {
            pb.pause();
            pb.seek(0.0);
        }
        self.view.playhead = 0.0;
        self.synced_playhead = 0.0;
        self.was_playing = false;
        self.transport = VoiceTransport::Stopped;
    }

    /// Move the playhead `delta` seconds, keeping the sound with it. Clamped to the timeline.
    pub fn nudge(&mut self, delta: f64, player: &mut SharedPlayer) {
        if !self.can_play() {
            return;
        }
        self.seek_to(self.view.playhead + delta, player);
    }

    /// Put the playhead at `t` seconds (clamped) and move the sound to it. A seek while
    /// playing keeps playing from the new place; the end stops.
    pub fn seek_to(&mut self, t: f64, player: &mut SharedPlayer) {
        if !self.can_play() {
            return;
        }
        let duration = self.duration();
        let to = if t.is_finite() { t.clamp(0.0, duration) } else { 0.0 };
        self.view.playhead = to;
        self.synced_playhead = to;
        if player.owner() == Some(PlayerOwner::Voice)
            && let Some(pb) = player.player(PlayerOwner::Voice)
        {
            pb.seek(to);
        }
        if to >= duration {
            // The end stops the sound; Play then starts over.
            if player.owner() == Some(PlayerOwner::Voice)
                && let Some(pb) = player.player(PlayerOwner::Voice)
            {
                pb.pause();
            }
            self.was_playing = false;
            self.transport = VoiceTransport::Stopped;
        } else if self.transport != VoiceTransport::Playing {
            // A moved playhead away from the start is paused part-way: Resume continues here.
            self.transport = if to > 0.0 { VoiceTransport::Paused } else { VoiceTransport::Stopped };
        }
    }

    pub fn is_playing(&self, player: &SharedPlayer) -> bool {
        self.transport == VoiceTransport::Playing && player.is_playing_for(PlayerOwner::Voice)
    }

    /// Seek to the start of word `i` of the timeline.
    pub fn seek_word(&mut self, i: usize) {
        if let Some(w) = self.timeline.as_ref().and_then(|t| t.words.get(i)) {
            self.view.playhead = w.start;
        }
    }

    /// Keep the playhead and playback together (mirrors the Transcribe tab).
    pub fn follow_playback(&mut self, player: &mut SharedPlayer, tx: &mut Tx) -> bool {
        // Another tab took the player: this bar shows stopped.
        if player.owner() != Some(PlayerOwner::Voice) {
            self.transport = VoiceTransport::Stopped;
            return false;
        }
        let Some(pb) = player.player(PlayerOwner::Voice) else { return false };
        if self.timeline.is_none() {
            return false;
        }
        if self.view.playhead != self.synced_playhead {
            pb.seek(self.view.playhead);
        }
        let playing = pb.is_playing();
        if !playing && self.transport == VoiceTransport::Playing {
            // The sound reached the end (or stopped): the bar shows Play again.
            self.transport = VoiceTransport::Stopped;
        }
        let changed = playing || self.was_playing;
        if changed {
            self.view.playhead = pb.position();
        }
        if playing {
            tx.wake_after(Duration::from_millis(33));
        }
        self.was_playing = playing;
        self.synced_playhead = self.view.playhead;
        changed
    }
}
