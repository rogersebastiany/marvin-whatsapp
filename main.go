package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log/slog"
	"math"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"time"

	_ "github.com/mattn/go-sqlite3"
	"github.com/mdp/qrterminal/v3"
	"go.mau.fi/whatsmeow"
	"go.mau.fi/whatsmeow/proto/waE2E"
	"go.mau.fi/whatsmeow/store/sqlstore"
	"go.mau.fi/whatsmeow/types"
	"go.mau.fi/whatsmeow/types/events"
	waLog "go.mau.fi/whatsmeow/util/log"
	"google.golang.org/protobuf/proto"
)

var (
	profile          string
	sessionDBPath    string
	inboxFile        string
	outboxFile       string
	outboxOffsetFile string
	audioDir         string

	listening atomic.Bool
	client    *whatsmeow.Client
)

func applyProfile(p string) {
	profile = p
	switch p {
	case "public":
		sessionDBPath = "session.db"
		inboxFile = "inbox.jsonl"
		outboxFile = "outbox.jsonl"
		outboxOffsetFile = ".outbox.offset"
		audioDir = "audio"
	case "private":
		sessionDBPath = "session_private.db"
		inboxFile = "inbox_private.jsonl"
		outboxFile = "outbox_private.jsonl"
		outboxOffsetFile = ".outbox_private.offset"
		audioDir = "audio_private"
	default:
		fmt.Fprintf(os.Stderr, "unknown profile %q (expected public|private)\n", p)
		os.Exit(2)
	}
}

type inboxMsg struct {
	From      string `json:"from"`
	Name      string `json:"name,omitempty"`
	Chat      string `json:"chat"`
	Text      string `json:"text,omitempty"`
	AudioPath string `json:"audioPath,omitempty"`
	Timestamp string `json:"timestamp"`
}

type outboxMsg struct {
	To        string `json:"to"`
	Message   string `json:"message,omitempty"`
	AudioPath string `json:"audioPath,omitempty"`
}

func main() {
	profileFlag := flag.String("profile", "public", "channel profile: public|private")
	flag.Parse()
	if env := os.Getenv("MARVIN_PROFILE"); env != "" {
		applyProfile(env)
	} else {
		applyProfile(*profileFlag)
	}

	listening.Store(true)

	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelInfo}))
	slog.SetDefault(logger)
	slog.Info("starting gateway", "profile", profile, "session", sessionDBPath, "inbox", inboxFile, "outbox", outboxFile)

	os.MkdirAll(audioDir, 0755)

	ctx := context.Background()

	dbLog := waLog.Stdout("DB", "WARN", true)
	container, err := sqlstore.New(ctx, "sqlite3", "file:"+sessionDBPath+"?_foreign_keys=on", dbLog)
	if err != nil {
		slog.Error("failed to create store", "error", err)
		os.Exit(1)
	}

	device, err := container.GetFirstDevice(ctx)
	if err != nil {
		slog.Error("failed to get device", "error", err)
		os.Exit(1)
	}

	clientLog := waLog.Stdout("Client", "WARN", true)
	client = whatsmeow.NewClient(device, clientLog)

	client.AddEventHandler(func(evt interface{}) {
		handleEvent(evt)
	})

	if client.Store.ID == nil {
		slog.Info("no session found, generating QR code...")
		qrChan, _ := client.GetQRChannel(ctx)
		if err := client.Connect(); err != nil {
			slog.Error("failed to connect", "error", err)
			os.Exit(1)
		}
		for evt := range qrChan {
			switch evt.Event {
			case "code":
				fmt.Println()
				qrterminal.GenerateHalfBlock(evt.Code, qrterminal.L, os.Stdout)
				fmt.Println("\nScan with WhatsApp to connect.")
			case "success":
				slog.Info("authenticated successfully")
			case "timeout":
				slog.Error("QR code timed out")
				os.Exit(1)
			}
		}
	} else {
		slog.Info("session found, connecting...", "jid", client.Store.ID.String())
		if err := client.Connect(); err != nil {
			slog.Error("failed to connect", "error", err)
			os.Exit(1)
		}
	}

	slog.Info("connected, waiting for messages...", "listening", listening.Load())

	// Preserve outbox.jsonl across restarts so pending replies queued while
	// the gateway was down survive the restart. watchOutbox seeks to the
	// current end-of-file so already-delivered lines aren't re-sent.
	go watchOutbox()

	quit := make(chan os.Signal, 1)
	signal.Notify(quit, os.Interrupt, syscall.SIGTERM)
	<-quit

	slog.Info("shutting down...")
	client.Disconnect()
}

func handleEvent(evt interface{}) {
	switch v := evt.(type) {
	case *events.Message:
		if !listening.Load() {
			return
		}

		from := v.Info.Sender.User
		if v.Info.Sender.Server == "lid" {
			if pn, err := client.Store.LIDs.GetPNForLID(context.Background(), v.Info.Sender); err == nil && !pn.IsEmpty() {
				from = pn.User
			}
		}

		chat := v.Info.Chat.String()
		ts := v.Info.Timestamp.Format(time.RFC3339)
		name := v.Info.PushName

		// Audio message — send straight to brain for transcription + Marvin check
		if v.Message.AudioMessage != nil {
			audioPath := saveAudio(v, from, chat)
			if audioPath != "" {
				slog.Info("audio to brain", "from", from, "audio", audioPath)
				appendInbox(inboxMsg{From: from, Name: name, Chat: chat, AudioPath: audioPath, Timestamp: ts})
			}
			return
		}

		// Extract text — send all to brain, it handles session/trigger logic
		var text string
		if v.Message.ExtendedTextMessage != nil {
			text = v.Message.ExtendedTextMessage.GetText()
		} else {
			text = v.Message.GetConversation()
		}

		if text == "" {
			return
		}

		slog.Info("text to brain", "from", from, "text", text)
		appendInbox(inboxMsg{From: from, Name: name, Chat: chat, Text: text, Timestamp: ts})
	}
}

func saveAudio(v *events.Message, from, chat string) string {
	slog.Info("audio received", "from", from, "seconds", v.Message.AudioMessage.GetSeconds())

	data, err := client.Download(context.Background(), v.Message.AudioMessage)
	if err != nil {
		slog.Error("failed to download audio", "error", err, "from", from)
		return ""
	}

	filename := fmt.Sprintf("%s_%s.ogg", from, v.Info.ID)
	path := filepath.Join(audioDir, filename)
	if err := os.WriteFile(path, data, 0644); err != nil {
		slog.Error("failed to save audio", "error", err)
		return ""
	}

	slog.Info("audio saved", "path", path, "size", len(data))
	return path
}

var marvinVariants = []string{
	"marvin", "maureen", "marven", "marvyn", "marwin",
	"marvel", "margin", "martin", "marcin", "marvim",
}

func containsMarvin(text string) bool {
	lower := strings.ToLower(text)
	for _, v := range marvinVariants {
		if strings.Contains(lower, v) {
			return true
		}
	}
	return false
}

func appendInbox(msg inboxMsg) {
	line, _ := json.Marshal(msg)
	f, err := os.OpenFile(inboxFile, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0644)
	if err != nil {
		slog.Error("failed to write inbox", "error", err)
		return
	}
	f.Write(append(line, '\n'))
	f.Close()
}

func loadOutboxOffset() int64 {
	data, err := os.ReadFile(outboxOffsetFile)
	if err != nil {
		return 0
	}
	off, err := strconv.ParseInt(strings.TrimSpace(string(data)), 10, 64)
	if err != nil {
		return 0
	}
	return off
}

func saveOutboxOffset(offset int64) {
	_ = os.WriteFile(outboxOffsetFile, []byte(strconv.FormatInt(offset, 10)), 0644)
}

func watchOutbox() {
	offset := loadOutboxOffset()
	slog.Info("outbox watcher starting", "offset", offset)

	for {
		time.Sleep(500 * time.Millisecond)

		info, err := os.Stat(outboxFile)
		if err != nil || info.Size() <= offset {
			continue
		}

		f, err := os.Open(outboxFile)
		if err != nil {
			continue
		}

		f.Seek(offset, 0)
		buf := make([]byte, info.Size()-offset)
		n, err := f.Read(buf)
		f.Close()
		if err != nil || n == 0 {
			continue
		}
		offset += int64(n)

		for _, line := range strings.Split(strings.TrimSpace(string(buf[:n])), "\n") {
			line = strings.TrimSpace(line)
			if line == "" {
				continue
			}
			var cmd outboxMsg
			if err := json.Unmarshal([]byte(line), &cmd); err != nil {
				slog.Error("invalid outbox line", "error", err, "line", line)
				continue
			}
			if cmd.AudioPath != "" {
				sendAudio(cmd)
			} else {
				sendMessage(cmd)
			}
		}
		saveOutboxOffset(offset)
	}
}

func sendMessage(cmd outboxMsg) {
	if cmd.To == "" || cmd.Message == "" {
		return
	}

	recipient := parseRecipient(cmd.To)
	if recipient.IsEmpty() {
		return
	}

	resp, err := client.SendMessage(context.Background(), recipient, &waE2E.Message{
		Conversation: proto.String(cmd.Message),
	})
	if err != nil {
		slog.Error("send failed", "error", err, "to", cmd.To)
	} else {
		slog.Info("sent text", "to", cmd.To, "id", resp.ID)
	}
}

func sendAudio(cmd outboxMsg) {
	if cmd.To == "" || cmd.AudioPath == "" {
		return
	}

	recipient := parseRecipient(cmd.To)
	if recipient.IsEmpty() {
		return
	}

	data, err := os.ReadFile(cmd.AudioPath)
	if err != nil {
		slog.Error("failed to read audio file", "error", err, "path", cmd.AudioPath)
		return
	}

	uploaded, err := client.Upload(context.Background(), data, whatsmeow.MediaAudio)
	if err != nil {
		slog.Error("failed to upload audio", "error", err)
		return
	}

	// Probe audio duration with ffprobe
	var seconds uint32
	out, err := exec.Command("ffprobe", "-v", "quiet", "-show_entries", "format=duration",
		"-of", "default=noprint_wrappers=1:nokey=1", cmd.AudioPath).Output()
	if err == nil {
		if dur, err := strconv.ParseFloat(strings.TrimSpace(string(out)), 64); err == nil {
			seconds = uint32(math.Ceil(dur))
		}
	}
	if seconds == 0 {
		seconds = 5 // fallback
	}

	msg := &waE2E.Message{
		AudioMessage: &waE2E.AudioMessage{
			URL:           proto.String(uploaded.URL),
			DirectPath:    proto.String(uploaded.DirectPath),
			MediaKey:      uploaded.MediaKey,
			Mimetype:      proto.String("audio/ogg; codecs=opus"),
			FileEncSHA256: uploaded.FileEncSHA256,
			FileSHA256:    uploaded.FileSHA256,
			FileLength:    proto.Uint64(uint64(len(data))),
			Seconds:       proto.Uint32(seconds),
			PTT:           proto.Bool(true), // voice note
		},
	}

	resp, err := client.SendMessage(context.Background(), recipient, msg)
	if err != nil {
		slog.Error("send audio failed", "error", err, "to", cmd.To)
	} else {
		slog.Info("sent audio", "to", cmd.To, "id", resp.ID)
	}
}

func parseRecipient(to string) types.JID {
	jid := to
	if !strings.Contains(jid, "@") {
		jid += "@s.whatsapp.net"
	}
	recipient, err := types.ParseJID(jid)
	if err != nil {
		slog.Error("invalid JID", "error", err, "to", to)
		return types.JID{}
	}
	return recipient
}
