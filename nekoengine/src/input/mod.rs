// Copyright 2026 Nekohazard
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// 
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::collections::HashSet;

use parking_lot::RwLock;
use winit::keyboard::KeyCode;

use crate::input::touch::TouchControls;

mod touch;

pub struct InputManager {
    pub pressed_keys: RwLock<HashSet<KeyCode>>,
    pub mouse_look_delta: RwLock<(f32, f32)>,
    pub touch_controls: RwLock<TouchControls>,
}

impl InputManager {
    pub fn new() -> Self {
        Self {
            pressed_keys: RwLock::new(HashSet::new()),
            touch_controls: RwLock::new(TouchControls::default()),
            mouse_look_delta: RwLock::new((0.0, 0.0)),
        }
    }

    pub fn get_snapshot(&self) -> HashSet<KeyCode> {
        self.pressed_keys.read().clone()
    }
}
