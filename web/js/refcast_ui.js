import { app } from "../../scripts/app.js";

const REFCAST_THEME = {
    "RefCastActorBuilder": { color: "#14382c", bgcolor: "#0b221a" },
    "RefCastActorLoader": { color: "#14382c", bgcolor: "#0b221a" },
    "RefCastMergeBundles": { color: "#1b4332", bgcolor: "#0f291e" },
    "RefCastInspector": { color: "#3d2c10", bgcolor: "#231908" },
    "RefCastSceneDirector": { color: "#3d2c10", bgcolor: "#231908" },
    "RefCastDurationHelper": { color: "#3d2c10", bgcolor: "#231908" },
    "RefCastModelBridge": { color: "#16324f", bgcolor: "#0c1d30" },
    "RefCastStageGuard": { color: "#2c2541", bgcolor: "#191526" },
    "RefCastFrameStitcher": { color: "#2c2541", bgcolor: "#191526" },
};

app.registerExtension({
    name: "ComfyUI.RefCast.UI",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        const theme = REFCAST_THEME[nodeData?.name];
        if (!theme) return;

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const res = origCreated ? origCreated.apply(this, arguments) : undefined;
            this.color = theme.color;
            this.bgcolor = theme.bgcolor;
            return res;
        };

        const origExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            if (origExecuted) origExecuted.apply(this, arguments);
            if (!message || !message.text) return;
            try {
                const summary = Array.isArray(message.text) ? message.text.join("\n") : String(message.text);
                this.properties = this.properties || {};
                this.properties.refcast_last_report = summary.slice(0, 600);
            } catch (_) {
                // ignore telemetry preview errors cleanly
            }
        };
    },
});
