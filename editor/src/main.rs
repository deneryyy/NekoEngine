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

use anyhow::Result;
use nekoengine::{Engine, WindowConfig};
use tracing_subscriber::{EnvFilter, fmt, layer::SubscriberExt, util::SubscriberInitExt};

use crate::editor::EditorPlugin;

mod editor;

fn main() -> Result<()> {
    let filter_layer = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));

    tracing_subscriber::registry()
        .with(tracing_tracy::TracyLayer::default())
        .with(fmt::layer())
        .with(filter_layer)
        .init();

    Engine::builder()
        .window(WindowConfig {
            title: "Nekohazard".to_string(),
            size: (800, 600),
            grab_cursor: false,
        })
        .add_plugin(EditorPlugin)
        .run()?;

    Ok(())
}
